import hashlib
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TextIO, cast

import chess
import chess.pgn
from confection import Config

from src.core.position_codec import PositionCodec
from src.engine import BeamSearchEngine, Engine, OnePlyEngine
from src.engine.evaluator import ActionValueEvaluator
from src.engine.tablebases import TablebaseSelector
from src.model.checkpoint import checkpoint_overrides
from src.model.chessformer import Chessformer

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger("Benchmark")

type EngineClass = type[BeamSearchEngine | OnePlyEngine]
ARCHITECTURE_FIELDS = (
    "input_dim",
    "move_vocab_size",
    "num_value_bins",
    "d_model",
    "nhead",
    "num_layers",
    "dim_feedforward",
)


@dataclass(frozen=True)
class BenchmarkSettings:
    seed: int
    opening_plies: int
    max_plies: int
    pgn_path: Path

    @classmethod
    def from_config(cls, config: Config) -> "BenchmarkSettings":
        settings = cls(
            seed=config["seed"],
            opening_plies=config["opening_plies"],
            max_plies=config["max_plies"],
            pgn_path=Path(config["pgn_path"]),
        )
        if settings.opening_plies < 0:
            message = "benchmark opening_plies must not be negative"
            raise ValueError(message)
        if settings.max_plies <= settings.opening_plies:
            message = "benchmark max_plies must be greater than opening_plies"
            raise ValueError(message)
        return settings


@dataclass(frozen=True)
class BenchmarkCandidate:
    name: Literal["A", "B"]
    checkpoint: Path
    checkpoint_hash: str
    architecture: tuple[int, ...]
    evaluator: ActionValueEvaluator


@dataclass(frozen=True)
class GameResult:
    game_index: int
    pair_index: int
    opening_seed: int
    candidate_a_is_white: bool
    result: str
    termination: str
    board: chess.Board
    opening_moves: tuple[str, ...]
    candidate_a_move_seconds: float
    candidate_b_move_seconds: float

    @property
    def candidate_a_score(self) -> float:
        if self.result == "1/2-1/2":
            return 0.5
        candidate_a_won = (self.result == "1-0") == self.candidate_a_is_white
        return 1.0 if candidate_a_won else 0.0


@dataclass(frozen=True)
class MatchResult:
    games: tuple[GameResult, ...]
    candidate_a_wins: int
    candidate_b_wins: int
    draws: int
    candidate_a_points: float
    score_interval: tuple[float, float]
    elo_difference: float
    elo_interval: tuple[float, float]
    better: Literal["A", "B", "inconclusive"]


class BenchmarkRunner:
    def __init__(
        self,
        config: Config,
        engine_class: EngineClass,
        checkpoint_a: Path,
        checkpoint_b: Path,
        tablebases: TablebaseSelector,
    ) -> None:
        if engine_class not in (BeamSearchEngine, OnePlyEngine):
            message = "Unsupported benchmark engine class"
            raise ValueError(message)
        self.settings = BenchmarkSettings.from_config(config["benchmark"])
        self.engine_class = engine_class
        self.tablebases = tablebases
        self.position_codec = PositionCodec(config["codec"])
        self.candidate_a = self._load_candidate("A", checkpoint_a, config)
        self.candidate_b = self._load_candidate("B", checkpoint_b, config)
        if self.candidate_a.architecture != self.candidate_b.architecture:
            message = "Benchmark checkpoints must use identical model architectures"
            raise ValueError(message)
        self._validate_codec(self.candidate_a.architecture)

    def run(self, game_count: int) -> MatchResult:
        if game_count <= 0 or game_count % 2:
            message = "Benchmark game count must be a positive even number"
            raise ValueError(message)

        logger.info(
            "Benchmarking %s checkpoints %s and %s over %d games",
            self.engine_class.__name__,
            self.candidate_a.checkpoint,
            self.candidate_b.checkpoint,
            game_count,
        )
        self._warm_up()
        self.settings.pgn_path.parent.mkdir(parents=True, exist_ok=True)
        results: list[GameResult] = []
        with self.settings.pgn_path.open("w", encoding="utf-8") as pgn_file:
            for pair_index in range(game_count // 2):
                opening_seed = self.settings.seed + pair_index
                opening = self._generate_opening(opening_seed)
                for candidate_a_is_white in (True, False):
                    result = self._play_game(
                        game_index=len(results) + 1,
                        pair_index=pair_index + 1,
                        opening_seed=opening_seed,
                        opening=opening,
                        candidate_a_is_white=candidate_a_is_white,
                    )
                    results.append(result)
                    self._write_pgn(pgn_file, result)
                    logger.info(
                        "Game %d/%d: %s in %d plies (%s)",
                        result.game_index,
                        game_count,
                        result.result,
                        result.board.ply(),
                        result.termination,
                    )

        match_result = self._summarize(tuple(results))
        logger.info(
            "Result A %d-%d-%d B, score %.1f/%d (95%% CI %.1f%%-%.1f%%), Elo %s [%s, %s]: %s",
            match_result.candidate_a_wins,
            match_result.draws,
            match_result.candidate_b_wins,
            match_result.candidate_a_points,
            game_count,
            match_result.score_interval[0] * 100,
            match_result.score_interval[1] * 100,
            self._format_elo(match_result.elo_difference),
            self._format_elo(match_result.elo_interval[0]),
            self._format_elo(match_result.elo_interval[1]),
            match_result.better,
        )
        return match_result

    def _load_candidate(
        self,
        name: Literal["A", "B"],
        checkpoint: Path,
        config: Config,
    ) -> BenchmarkCandidate:
        logger.info("Loading checkpoint %s", checkpoint)
        overrides = checkpoint_overrides(checkpoint, config)
        model = Chessformer.load_from_checkpoint(checkpoint, **overrides)  # type: ignore[arg-type]
        hparams = cast("Mapping[str, object]", model.hparams)
        try:
            architecture = tuple(int(cast("int", hparams[field])) for field in ARCHITECTURE_FIELDS)
        except (KeyError, TypeError, ValueError) as error:
            message = f"Checkpoint {checkpoint} has invalid architecture metadata"
            raise ValueError(message) from error
        return BenchmarkCandidate(
            name=name,
            checkpoint=checkpoint,
            checkpoint_hash=self._hash_file(checkpoint),
            architecture=architecture,
            evaluator=ActionValueEvaluator(model, self.position_codec),
        )

    def _validate_codec(self, architecture: tuple[int, ...]) -> None:
        feature_count = self.position_codec.encode(chess.Board()).shape[-1]
        if architecture[0] != feature_count:
            message = "Benchmark checkpoint input_dim does not match position codec"
            raise ValueError(message)
        if architecture[1] != len(self.position_codec.moves):
            message = "Benchmark checkpoint move_vocab_size does not match position codec"
            raise ValueError(message)

    def _warm_up(self) -> None:
        board = chess.Board()
        moves = sorted(board.legal_moves, key=lambda move: move.uci())
        self.candidate_a.evaluator.score_moves([(board, moves)])
        self.candidate_b.evaluator.score_moves([(board, moves)])

    def _generate_opening(self, seed: int) -> tuple[chess.Move, ...]:
        rng = random.Random(seed)
        for _ in range(100):
            board = chess.Board()
            moves: list[chess.Move] = []
            for _ in range(self.settings.opening_plies):
                legal_moves = sorted(board.legal_moves, key=lambda move: move.uci())
                if not legal_moves:
                    break
                move = rng.choice(legal_moves)
                moves.append(move)
                board.push(move)
            if len(moves) == self.settings.opening_plies and not board.is_game_over(
                claim_draw=True
            ):
                return tuple(moves)
        message = "Failed to generate a non-terminal benchmark opening"
        raise RuntimeError(message)

    def _play_game(
        self,
        game_index: int,
        pair_index: int,
        opening_seed: int,
        opening: tuple[chess.Move, ...],
        candidate_a_is_white: bool,
    ) -> GameResult:
        board = chess.Board()
        for opening_move in opening:
            board.push(opening_move)

        engine_seed = opening_seed
        engine_a = self._new_engine(self.candidate_a, engine_seed)
        engine_b = self._new_engine(self.candidate_b, engine_seed)
        white_engine = engine_a if candidate_a_is_white else engine_b
        black_engine = engine_b if candidate_a_is_white else engine_a
        candidate_a_move_seconds = 0.0
        candidate_b_move_seconds = 0.0

        while True:
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                result = outcome.result()
                termination = outcome.termination.name.lower()
                break
            if board.ply() >= self.settings.max_plies:
                result = "1/2-1/2"
                termination = "max_plies"
                break

            candidate_a_turn = board.turn == candidate_a_is_white
            engine = white_engine if board.turn == chess.WHITE else black_engine
            started_at = time.perf_counter()
            try:
                move = engine.play(board.copy(stack=True))
            except Exception:
                logger.exception("Engine failed in benchmark game %d", game_index)
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "engine_exception"
                break
            elapsed = time.perf_counter() - started_at
            if candidate_a_turn:
                candidate_a_move_seconds += elapsed
            else:
                candidate_b_move_seconds += elapsed

            if move is None:
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "no_move"
                break
            if move not in board.legal_moves:
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "illegal_move"
                break
            board.push(move)

        return GameResult(
            game_index=game_index,
            pair_index=pair_index,
            opening_seed=opening_seed,
            candidate_a_is_white=candidate_a_is_white,
            result=result,
            termination=termination,
            board=board.copy(stack=True),
            opening_moves=tuple(move.uci() for move in opening),
            candidate_a_move_seconds=candidate_a_move_seconds,
            candidate_b_move_seconds=candidate_b_move_seconds,
        )

    def _new_engine(self, candidate: BenchmarkCandidate, seed: int) -> Engine:
        if self.engine_class is OnePlyEngine:
            return OnePlyEngine(candidate.evaluator, self.tablebases, rng_seed=seed)
        return BeamSearchEngine(candidate.evaluator, self.tablebases)

    def _write_pgn(self, pgn_file: TextIO, result: GameResult) -> None:
        game = chess.pgn.Game.from_board(result.board)
        candidate_a = self.candidate_a
        candidate_b = self.candidate_b
        white = candidate_a if result.candidate_a_is_white else candidate_b
        black = candidate_b if result.candidate_a_is_white else candidate_a
        game.headers.update(
            {
                "Event": "Vito benchmark",
                "Round": str(result.game_index),
                "White": f"{self.engine_class.__name__} checkpoint {white.name}",
                "Black": f"{self.engine_class.__name__} checkpoint {black.name}",
                "Result": result.result,
                "Termination": result.termination,
                "Pair": str(result.pair_index),
                "OpeningSeed": str(result.opening_seed),
                "OpeningMoves": " ".join(result.opening_moves),
                "WhiteCheckpoint": str(white.checkpoint),
                "BlackCheckpoint": str(black.checkpoint),
                "WhiteCheckpointSHA256": white.checkpoint_hash,
                "BlackCheckpointSHA256": black.checkpoint_hash,
                "CandidateAMoveSeconds": f"{result.candidate_a_move_seconds:.6f}",
                "CandidateBMoveSeconds": f"{result.candidate_b_move_seconds:.6f}",
            }
        )
        pgn_file.write(f"{game}\n\n")
        pgn_file.flush()

    def _summarize(self, games: tuple[GameResult, ...]) -> MatchResult:
        scores = [game.candidate_a_score for game in games]
        candidate_a_wins = scores.count(1.0)
        candidate_b_wins = scores.count(0.0)
        draws = scores.count(0.5)
        candidate_a_points = sum(scores)
        pair_scores = [
            (scores[index] + scores[index + 1]) / 2 for index in range(0, len(scores), 2)
        ]
        score = candidate_a_points / len(games)
        score_interval = self._hoeffding_interval(sum(pair_scores), len(pair_scores))
        elo_difference = self._score_to_elo(score)
        elo_interval = tuple(self._score_to_elo(value) for value in score_interval)
        lower, upper = score_interval
        better: Literal["A", "B", "inconclusive"] = "inconclusive"
        if lower > 0.5:
            better = "A"
        elif upper < 0.5:
            better = "B"
        return MatchResult(
            games=games,
            candidate_a_wins=candidate_a_wins,
            candidate_b_wins=candidate_b_wins,
            draws=draws,
            candidate_a_points=candidate_a_points,
            score_interval=score_interval,
            elo_difference=elo_difference,
            elo_interval=cast("tuple[float, float]", elo_interval),
            better=better,
        )

    @staticmethod
    def _hoeffding_interval(score_sum: float, samples: int) -> tuple[float, float]:
        confidence = 0.95
        score = score_sum / samples
        margin = math.sqrt(math.log(2 / (1 - confidence)) / (2 * samples))
        return max(0.0, score - margin), min(1.0, score + margin)

    @staticmethod
    def _score_to_elo(score: float) -> float:
        if score <= 0:
            return -math.inf
        if score >= 1:
            return math.inf
        return 400 * math.log10(score / (1 - score))

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _format_elo(value: float) -> str:
        if math.isinf(value):
            return "+inf" if value > 0 else "-inf"
        return f"{value:+.1f}"
