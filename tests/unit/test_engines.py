from typing import override
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest
import torch

from src.core.position_codec import PositionCodec
from src.engine.beam_search import BeamSearchEngine
from src.engine.evaluator import ActionValueEvaluator
from src.engine.one_ply import OnePlyEngine
from src.engine.tablebases import TablebaseSelector


class _MoveIdModel(torch.nn.Module):
    @override
    def forward(
        self,
        _board_features: torch.Tensor,
        move_ids: torch.Tensor,
    ) -> torch.Tensor:
        zeros = torch.zeros_like(move_ids, dtype=torch.float32)
        return torch.stack((zeros, move_ids.float()), dim=1)


@pytest.fixture
def move_evaluator() -> MagicMock:
    evaluator = MagicMock(spec=ActionValueEvaluator)

    def score_moves(
        positions: list[tuple[chess.Board, list[chess.Move]]],
    ) -> list[np.ndarray]:
        return [
            np.array(
                [0.9 if move == chess.Move.from_uci("e2e4") else 0.1 for move in moves],
                dtype=np.float32,
            )
            for _, moves in positions
        ]

    evaluator.score_moves.side_effect = score_moves
    return evaluator


@pytest.fixture
def tablebases() -> MagicMock:
    selector = MagicMock(spec=TablebaseSelector)
    selector.select_move.return_value = None
    return selector


def test_evaluator_scores_multiple_positions_in_batches() -> None:
    first_board = chess.Board()
    second_board = chess.Board()
    second_board.push_uci("e2e4")
    first_moves = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")]
    second_moves = [chess.Move.from_uci("e7e5")]
    move_ids: dict[str, int] = {"e2e4": 0, "d2d4": 1, "e7e5": 2}
    position_codec = MagicMock(spec=PositionCodec)
    position_codec.encode.return_value = np.zeros((64, 18), dtype=np.float32)
    position_codec.uci_to_index.side_effect = move_ids.__getitem__
    evaluator = ActionValueEvaluator(
        _MoveIdModel(),
        position_codec,
        device="cpu",
        batch_size=2,
    )

    scores = evaluator.score_moves([(first_board, first_moves), (second_board, second_moves)])

    assert position_codec.encode.call_count == 2
    np.testing.assert_allclose(scores[0], [0.5, 0.7310586], rtol=1e-6)
    np.testing.assert_allclose(scores[1], [0.880797], rtol=1e-6)


def test_one_ply_selects_highest_scoring_move_without_mutating_board(
    move_evaluator: MagicMock,
    tablebases: MagicMock,
) -> None:
    board = chess.Board()
    original_fen = board.fen()
    engine = OnePlyEngine(move_evaluator, tablebases)

    move = engine.play(board)

    assert move == chess.Move.from_uci("e2e4")
    assert board.fen() == original_fen


@pytest.mark.parametrize("engine_type", [OnePlyEngine, BeamSearchEngine])
def test_engines_return_immediate_mate_without_mutating_board(
    engine_type: type[OnePlyEngine] | type[BeamSearchEngine],
    move_evaluator: MagicMock,
    tablebases: MagicMock,
) -> None:
    engine = (
        BeamSearchEngine(move_evaluator, tablebases, time_limit=0.01)
        if engine_type is BeamSearchEngine
        else OnePlyEngine(move_evaluator, tablebases)
    )
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    original_fen = board.fen()

    move = engine.play(board)

    assert move is not None
    board.push(move)
    assert board.is_checkmate()
    board.pop()
    assert board.fen() == original_fen
