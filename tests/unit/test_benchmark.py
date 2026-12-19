import math
from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import chess
import chess.pgn
import pytest
from click.testing import CliRunner

import src.cli as cli_module
from src import benchmark
from src.core.config import load_config
from src.engine import BeamSearchEngine, Engine, OnePlyEngine
from src.engine.evaluator import ActionValueEvaluator
from src.engine.tablebases import TablebaseSelector
from src.model.chessformer import Chessformer

ARCHITECTURE = (18, 1968, 128, 384, 12, 12, 256)


class FirstLegalEngine:
    def play(self, board: chess.Board) -> chess.Move | None:
        return min(board.legal_moves, key=lambda move: move.uci())


class NoneEngine:
    def play(self, _board: chess.Board) -> chess.Move | None:
        return None


class IllegalEngine:
    def play(self, _board: chess.Board) -> chess.Move | None:
        return chess.Move.from_uci("a1a8")


class FailingEngine:
    def play(self, _board: chess.Board) -> chess.Move | None:
        message = "failed"
        raise RuntimeError(message)


def _candidate(name: Literal["A", "B"], architecture: tuple[int, ...] = ARCHITECTURE):
    return benchmark.BenchmarkCandidate(
        name=name,
        checkpoint=Path(f"{name}.ckpt"),
        checkpoint_hash=name.lower() * 64,
        architecture=architecture,
        evaluator=MagicMock(spec=ActionValueEvaluator),
    )


def _runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    opening_plies: int = 4,
    max_plies: int = 6,
) -> benchmark.BenchmarkRunner:
    config = load_config()
    config["benchmark"]["opening_plies"] = opening_plies
    config["benchmark"]["max_plies"] = max_plies
    config["benchmark"]["pgn_path"] = str(tmp_path / "benchmark.pgn")

    def load_candidate(
        runner: benchmark.BenchmarkRunner,
        name: Literal["A", "B"],
        checkpoint: Path,
        candidate_config,
    ):
        del runner, checkpoint, candidate_config
        return _candidate(name)

    monkeypatch.setattr(benchmark.BenchmarkRunner, "_load_candidate", load_candidate)
    return benchmark.BenchmarkRunner(
        config,
        BeamSearchEngine,
        Path("A.ckpt"),
        Path("B.ckpt"),
        MagicMock(spec=TablebaseSelector),
    )


def test_benchmark_rejects_mismatched_checkpoint_architectures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config()
    config["benchmark"]["pgn_path"] = str(tmp_path / "benchmark.pgn")

    def load_candidate(
        runner: benchmark.BenchmarkRunner,
        name: Literal["A", "B"],
        checkpoint: Path,
        candidate_config,
    ):
        del runner, checkpoint, candidate_config
        architecture = ARCHITECTURE if name == "A" else (*ARCHITECTURE[:-1], 512)
        return _candidate(name, architecture)

    monkeypatch.setattr(benchmark.BenchmarkRunner, "_load_candidate", load_candidate)

    with pytest.raises(ValueError, match="identical model architectures"):
        benchmark.BenchmarkRunner(
            config,
            BeamSearchEngine,
            Path("A.ckpt"),
            Path("B.ckpt"),
            MagicMock(spec=TablebaseSelector),
        )


def test_benchmark_loads_each_checkpoint_once_and_reuses_its_evaluator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config()
    config["benchmark"]["pgn_path"] = str(tmp_path / "benchmark.pgn")
    checkpoint_a = tmp_path / "A.ckpt"
    checkpoint_b = tmp_path / "B.ckpt"
    checkpoint_a.write_bytes(b"A")
    checkpoint_b.write_bytes(b"B")
    architecture = dict(zip(benchmark.ARCHITECTURE_FIELDS, ARCHITECTURE, strict=True))
    models = [MagicMock(spec=Chessformer), MagicMock(spec=Chessformer)]
    for model in models:
        model.hparams = architecture
    load_model = MagicMock(side_effect=models)
    evaluators = [MagicMock(spec=ActionValueEvaluator), MagicMock(spec=ActionValueEvaluator)]
    evaluator_class = MagicMock(side_effect=evaluators)
    monkeypatch.setattr(benchmark, "checkpoint_overrides", MagicMock(return_value={}))
    monkeypatch.setattr(benchmark.Chessformer, "load_from_checkpoint", load_model)
    monkeypatch.setattr(benchmark, "ActionValueEvaluator", evaluator_class)

    runner = benchmark.BenchmarkRunner(
        config,
        BeamSearchEngine,
        checkpoint_a,
        checkpoint_b,
        MagicMock(spec=TablebaseSelector),
    )

    assert load_model.call_count == 2
    assert runner.candidate_a.evaluator is evaluators[0]
    assert runner.candidate_b.evaluator is evaluators[1]
    assert runner.candidate_a.checkpoint_hash != runner.candidate_b.checkpoint_hash


def test_benchmark_uses_paired_openings_and_fresh_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path, monkeypatch)
    create_engine = MagicMock(side_effect=lambda *_: FirstLegalEngine())
    monkeypatch.setattr(runner, "_new_engine", create_engine)

    result = runner.run(2)

    assert len(result.games) == 2
    assert result.games[0].opening_moves == result.games[1].opening_moves
    assert result.games[0].candidate_a_is_white
    assert not result.games[1].candidate_a_is_white
    assert result.draws == 2
    assert result.better == "inconclusive"
    assert create_engine.call_count == 4
    runner.candidate_a.evaluator.score_moves.assert_called_once()
    runner.candidate_b.evaluator.score_moves.assert_called_once()

    with runner.settings.pgn_path.open(encoding="utf-8") as pgn_file:
        games = []
        while game := chess.pgn.read_game(pgn_file):
            games.append(game)
    assert len(games) == 2
    assert games[0].headers["OpeningMoves"] == games[1].headers["OpeningMoves"]
    assert games[0].headers["WhiteCheckpoint"] == "A.ckpt"
    assert games[1].headers["WhiteCheckpoint"] == "B.ckpt"


@pytest.mark.parametrize(
    ("engine", "termination"),
    [
        (NoneEngine(), "no_move"),
        (IllegalEngine(), "illegal_move"),
        (FailingEngine(), "engine_exception"),
    ],
)
def test_benchmark_engine_failures_are_forfeits(
    engine: Engine,
    termination: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path, monkeypatch, opening_plies=0, max_plies=2)
    create_engine = MagicMock(side_effect=[engine, FirstLegalEngine()])
    monkeypatch.setattr(runner, "_new_engine", create_engine)

    result = runner._play_game(1, 1, 42, (), candidate_a_is_white=True)

    assert result.result == "0-1"
    assert result.termination == termination
    assert result.candidate_a_score == 0.0


def test_benchmark_scores_claimable_draws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path, monkeypatch, opening_plies=0, max_plies=20)
    opening = tuple(
        chess.Move.from_uci(uci)
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8")
    )

    result = runner._play_game(1, 1, 42, opening, candidate_a_is_white=True)

    assert result.result == "1/2-1/2"
    assert result.termination == "threefold_repetition"


def test_benchmark_constructs_the_selected_engine_for_both_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path, monkeypatch)

    beam = runner._new_engine(runner.candidate_a, 42)
    assert type(beam) is BeamSearchEngine
    assert beam.evaluator is runner.candidate_a.evaluator

    runner.engine_class = OnePlyEngine
    one_ply = runner._new_engine(runner.candidate_b, 42)
    assert type(one_ply) is OnePlyEngine
    assert one_ply.evaluator is runner.candidate_b.evaluator


def test_benchmark_requires_positive_even_game_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="positive even"):
        runner.run(3)


def test_match_summary_declares_better_only_outside_confidence_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(tmp_path, monkeypatch, opening_plies=0, max_plies=2)
    games = tuple(
        benchmark.GameResult(
            game_index=index + 1,
            pair_index=index // 2 + 1,
            opening_seed=index // 2,
            candidate_a_is_white=index % 2 == 0,
            result="1-0" if index % 2 == 0 else "0-1",
            termination="checkmate",
            board=chess.Board(),
            opening_moves=(),
            candidate_a_move_seconds=0.0,
            candidate_b_move_seconds=0.0,
        )
        for index in range(16)
    )

    result = runner._summarize(games)

    assert result.candidate_a_wins == 16
    assert result.better == "A"
    assert result.score_interval[0] > 0.5
    assert math.isinf(result.elo_difference)


def test_benchmark_cli_passes_one_engine_class_to_both_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_a = tmp_path / "A.ckpt"
    checkpoint_b = tmp_path / "B.ckpt"
    checkpoint_a.touch()
    checkpoint_b.touch()
    runner_class = MagicMock(spec=benchmark.BenchmarkRunner)
    tablebases = MagicMock(spec=TablebaseSelector)
    tablebase_class = MagicMock(spec=TablebaseSelector, return_value=tablebases)
    monkeypatch.setattr(cli_module, "BenchmarkRunner", runner_class)
    monkeypatch.setattr(cli_module, "TablebaseSelector", tablebase_class)

    result = CliRunner().invoke(
        cli_module.cli,
        [
            "benchmark",
            "--engine",
            "beam",
            "--checkpoint-a",
            str(checkpoint_a),
            "--checkpoint-b",
            str(checkpoint_b),
            "--games",
            "2",
        ],
    )

    assert result.exit_code == 0
    assert runner_class.call_args.args[1:] == (
        BeamSearchEngine,
        checkpoint_a,
        checkpoint_b,
        tablebases,
    )
    runner_class.return_value.run.assert_called_once_with(2)
    tablebases.close.assert_called_once_with()


def test_benchmark_cli_rejects_odd_games_before_loading_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_a = tmp_path / "A.ckpt"
    checkpoint_b = tmp_path / "B.ckpt"
    checkpoint_a.touch()
    checkpoint_b.touch()
    runner_class = MagicMock(spec=benchmark.BenchmarkRunner)
    tablebase_class = MagicMock(spec=TablebaseSelector)
    monkeypatch.setattr(cli_module, "BenchmarkRunner", runner_class)
    monkeypatch.setattr(cli_module, "TablebaseSelector", tablebase_class)

    result = CliRunner().invoke(
        cli_module.cli,
        [
            "benchmark",
            "--engine",
            "beam",
            "--checkpoint-a",
            str(checkpoint_a),
            "--checkpoint-b",
            str(checkpoint_b),
            "--games",
            "3",
        ],
    )

    assert result.exit_code != 0
    assert "game count must be even" in result.output
    runner_class.assert_not_called()
    tablebase_class.assert_not_called()
