import logging
import threading
import time
from collections.abc import Mapping
from typing import Any, cast

import berserk
import chess
from berserk.exceptions import ResponseError

from src.engine.protocol import Engine
from src.lichess.settings import LichessSettings


class LichessBot:
    def __init__(
        self,
        engine: Engine,
        client: berserk.Client,
        settings: LichessSettings,
    ) -> None:
        self.logger = logging.getLogger(type(self).__name__)
        self.engine = engine
        self._engine_lock = threading.Lock()
        self.client = client
        self.settings = settings
        self.game_bot_color: dict[str, chess.Color] = {}
        self.game_initial_fen: dict[str, str] = {}
        self.last_moves: dict[str, str] = {}
        self.handled_challenges: set[str] = set()
        self.bot_id = self._load_bot_id()

    @staticmethod
    def _is_not_found_error(err: ResponseError) -> bool:
        msg = str(err).lower()
        return "404" in msg or "not found" in msg

    @staticmethod
    def _is_transient_network_error(err: Exception) -> bool:
        msg = str(err).lower()
        markers = (
            "connection aborted",
            "remote end closed connection",
            "remotedisconnected",
            "connection reset",
            "connection refused",
            "timed out",
            "temporarily unavailable",
        )
        return any(marker in msg for marker in markers)

    @staticmethod
    def _is_not_your_turn_error(err: ResponseError) -> bool:
        msg = str(err).lower()
        return "not your turn" in msg

    def _make_move_with_retry(self, game_id: str, move_uci: str) -> bool:
        had_transient_failure = False

        for attempt in range(1, self.settings.move_retry_attempts + 1):
            try:
                self.client.bots.make_move(game_id, move_uci)
                return True  # noqa: TRY300
            except ResponseError as e:
                if had_transient_failure and self._is_not_your_turn_error(e):
                    self.logger.info(
                        "Move %s in game %s was already applied on the server",
                        move_uci,
                        game_id,
                    )
                    return True
                raise
            except Exception as e:
                if not self._is_transient_network_error(e):
                    raise

                had_transient_failure = True
                if attempt == self.settings.move_retry_attempts:
                    self.logger.error(  # noqa: TRY400
                        "Move send failed after %d attempts: %s",
                        self.settings.move_retry_attempts,
                        e,
                    )
                    return False

                wait_s = self.settings.move_retry_initial_delay_seconds * (
                    self.settings.move_retry_backoff_factor ** (attempt - 1)
                )
                self.logger.warning(
                    "Transient move send error; retrying %d/%d in %.1fs: %s",
                    attempt,
                    self.settings.move_retry_attempts,
                    wait_s,
                    e,
                )
                time.sleep(wait_s)

        return False

    def _accept_challenge_with_retry(self, challenge_id: str) -> bool:
        for attempt in range(self.settings.challenge_accept_retry_attempts):
            try:
                self.client.bots.accept_challenge(challenge_id)
                return True  # noqa: TRY300
            except ResponseError as e:
                if (
                    attempt < self.settings.challenge_accept_retry_attempts - 1
                    and self._is_not_found_error(e)
                ):
                    # lichess sometimes emitted challenge events before accept endpoint catched up
                    time.sleep(self.settings.challenge_accept_retry_delay_seconds)
                    continue
                self.logger.error(  # noqa: TRY400
                    "Challenge %s acceptance failed: %s", challenge_id, e
                )
                return False
        return False

    def _load_bot_id(self) -> str | None:
        try:
            me = self.client.account.get()
            bot_id = str(me.get("id") or "").strip().lower()
            if bot_id:
                self.logger.info("Loaded bot account %s", bot_id)
                return bot_id
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to fetch bot account ID: %s", e)
        return None

    @staticmethod
    def _extract_player_id(player: Mapping[str, Any] | None) -> str | None:
        if not isinstance(player, dict):
            return None

        for key in ("id", "name", "username"):
            value = player.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()

        nested_user = player.get("user")
        if isinstance(nested_user, dict):
            for key in ("id", "name", "username"):
                value = nested_user.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().lower()

        return None

    def _infer_bot_color_from_gamefull(self, event: Mapping[str, Any]) -> chess.Color | None:
        if not self.bot_id:
            return None

        white_id = self._extract_player_id(event.get("white"))
        black_id = self._extract_player_id(event.get("black"))

        if white_id == self.bot_id:
            return chess.WHITE
        if black_id == self.bot_id:
            return chess.BLACK

        return None

    @staticmethod
    def _build_board(initial_fen: str, moves_str: str) -> chess.Board:
        board = chess.Board() if initial_fen == "startpos" else chess.Board(initial_fen)
        moves = moves_str.split() if moves_str else []
        for mv in moves:
            board.push_uci(mv)
        return board

    def run(self) -> None:
        self.logger.info("Bot started; listening for events")

        try:
            for raw_event in self.client.bots.stream_incoming_events():
                event = cast("Mapping[str, Any]", raw_event)
                t = event["type"]

                if t == "challenge":
                    self._handle_challenge(event["challenge"])

                elif t == "gameStart":
                    game_id = event["game"]["id"]
                    self.logger.info("Game %s started", game_id)
                    threading.Thread(target=self._play_game, args=(game_id,), daemon=True).start()
        except KeyboardInterrupt:
            self.logger.info("Bot stopped by user")

    def _handle_challenge(self, challenge: Mapping[str, Any]) -> None:
        challenge_id = str(challenge.get("id") or "").strip()
        if not challenge_id:
            self.logger.warning("Skipping challenge without an ID")
            return

        if challenge_id in self.handled_challenges:
            return

        direction = challenge.get("direction")
        status = challenge.get("status")

        if direction not in (None, "in"):
            self.logger.info(
                "Ignoring non-incoming challenge %s with direction %s",
                challenge_id,
                direction,
            )
            self.handled_challenges.add(challenge_id)
            return

        if status not in (None, "created"):
            self.logger.info(
                "Skipping non-open challenge %s with status %s",
                challenge_id,
                status,
            )
            self.handled_challenges.add(challenge_id)
            return

        self.logger.info("Received challenge from %s", challenge["challenger"]["name"])

        time_control = challenge.get("timeControl") or {}
        tc_type = time_control.get("type")
        limit = time_control.get("limit")
        increment = time_control.get("increment")

        time_control_pair = self._time_control_pair(limit, increment)
        if tc_type == "clock" and time_control_pair in self.settings.accepted_time_controls:
            accepted = self._accept_challenge_with_retry(challenge_id)
            if accepted:
                self.logger.info("Accepted challenge %s", challenge_id)
                self.handled_challenges.add(challenge_id)
            return

        self.logger.info("Declining challenge %s with time control %s", challenge_id, time_control)
        try:
            self.client.bots.decline_challenge(challenge_id, reason="timeControl")
            self.handled_challenges.add(challenge_id)
        except ResponseError as e:
            self.logger.error(  # noqa: TRY400
                "Challenge %s decline failed: %s", challenge_id, e
            )

    def _play_game(self, game_id: str) -> None:
        self.logger.info("Playing game %s", game_id)

        self.game_initial_fen[game_id] = "startpos"
        self.last_moves[game_id] = "_INIT_"

        try:
            for raw_event in self.client.bots.stream_game_state(game_id):
                event = cast("Mapping[str, Any]", raw_event)
                etype = event["type"]

                if etype == "gameFull":
                    initial_fen = event.get("initialFen") or "startpos"
                    self.game_initial_fen[game_id] = initial_fen

                    bot_color = self._infer_bot_color_from_gamefull(event)
                    if bot_color is not None:
                        self.game_bot_color[game_id] = bot_color
                        self.logger.info(
                            "Playing game %s as %s",
                            game_id,
                            "white" if bot_color == chess.WHITE else "black",
                        )

                    state = cast(
                        "Mapping[str, Any]",
                        event.get("state") if isinstance(event.get("state"), dict) else {},
                    )
                    moves_str = state.get("moves", "")

                    if moves_str == self.last_moves.get(game_id, ""):
                        continue

                    board = self._build_board(initial_fen, moves_str)
                    self.last_moves[game_id] = moves_str

                    if self._should_move(game_id, board):
                        self._make_move(game_id, board)

                elif etype == "gameState":
                    moves_str = event.get("moves", "")
                    if moves_str == self.last_moves.get(game_id, ""):
                        continue

                    initial_fen = self.game_initial_fen.get(game_id, "startpos")
                    board = self._build_board(initial_fen, moves_str)
                    self.last_moves[game_id] = moves_str

                    if self._should_move(game_id, board):
                        self._make_move(game_id, board)

        except Exception:
            self.logger.exception("Game %s failed", game_id)

        finally:
            self.game_bot_color.pop(game_id, None)
            self.game_initial_fen.pop(game_id, None)
            self.last_moves.pop(game_id, None)

    def _should_move(self, game_id: str, board: chess.Board) -> bool:
        if board.is_game_over():
            return False

        bot_color = self.game_bot_color.get(game_id)
        if bot_color is None:
            return False

        return board.turn == bot_color

    @staticmethod
    def _time_control_pair(limit: object, increment: object) -> tuple[int, int] | None:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not isinstance(increment, int)
            or isinstance(increment, bool)
        ):
            return None
        return limit, increment

    def _make_move(self, game_id: str, board: chess.Board) -> None:
        try:
            start = time.time()

            with self._engine_lock:
                move = self.engine.play(board)

            if move is None:
                self.logger.warning("Engine returned no move for game %s; resigning", game_id)
                self.client.bots.resign_game(game_id)
                return

            move_uci = move.uci()

            sent = self._make_move_with_retry(game_id, move_uci)
            if not sent:
                return

            self.logger.info(
                "Played %s in game %s in %.2fs",
                move_uci,
                game_id,
                time.time() - start,
            )

        except ResponseError as e:
            self.logger.error(  # noqa: TRY400
                "Lichess API error in game %s: %s", game_id, e
            )
            if hasattr(e, "response") and e.response is not None:
                self.logger.error(  # noqa: TRY400
                    "Lichess API response: %s", e.response.text
                )
        except Exception:
            self.logger.exception("Unexpected move failure in game %s", game_id)
