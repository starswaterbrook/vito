from typing import cast
from unittest.mock import MagicMock

import berserk
import chess
import pytest
from berserk.clients import Account, Bots

from src.engine.protocol import Engine
from src.lichess.bot import LichessBot
from src.lichess.settings import LichessSettings

pytestmark = pytest.mark.e2e


def test_game_event_flows_from_board_reconstruction_to_move_submission() -> None:
    engine = MagicMock(spec=Engine)
    engine.play.return_value = chess.Move.from_uci("e2e4")
    client = MagicMock(spec=berserk.Client)
    client.account = MagicMock(spec=Account)
    client.bots = MagicMock(spec=Bots)
    client.account.get.return_value = {"id": "test-bot"}
    game_events: list[dict[str, object]] = [
        {
            "type": "gameFull",
            "initialFen": "startpos",
            "white": {"id": "test-bot"},
            "black": {"id": "opponent"},
            "state": {"moves": ""},
        }
    ]
    client.bots.stream_game_state.return_value = game_events
    settings = LichessSettings(
        accepted_time_controls=frozenset({(60, 0)}),
        move_retry_attempts=1,
        move_retry_initial_delay_seconds=0.0,
        move_retry_backoff_factor=1.0,
        challenge_accept_retry_attempts=1,
        challenge_accept_retry_delay_seconds=0.0,
    )
    bot = LichessBot(engine, client, settings)

    bot._play_game("game")

    played_board = cast("chess.Board", engine.play.call_args.args[0])
    assert played_board.fen() == chess.Board().fen()
    client.bots.make_move.assert_called_once_with("game", "e2e4")
    assert "game" not in bot.game_bot_color
    assert "game" not in bot.game_initial_fen
    assert "game" not in bot.last_moves
