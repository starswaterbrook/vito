from unittest.mock import MagicMock

import chess
import numpy as np
import pytest
import torch

from src.core.config import load_config
from src.core.position_codec import PositionCodec
from src.engine.evaluator import ActionValueEvaluator
from src.engine.one_ply import OnePlyEngine
from src.engine.tablebases import TablebaseSelector
from src.model.chessformer import Chessformer

pytestmark = pytest.mark.e2e


def test_model_scores_flow_through_evaluator_and_engine() -> None:
    position_codec = PositionCodec(load_config()["codec"])
    model = Chessformer(
        input_dim=18,
        move_vocab_size=len(position_codec.moves),
        num_value_bins=5,
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=8,
        loss_sigma=0.05,
        learning_rate=0.001,
        optimizer_beta1=0.9,
        optimizer_beta2=0.98,
        optimizer_epsilon=1e-7,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    evaluator = ActionValueEvaluator(model, position_codec, device="cpu", batch_size=4)
    tablebases = MagicMock(spec=TablebaseSelector)
    tablebases.select_move.return_value = None
    engine = OnePlyEngine(evaluator, tablebases)
    board = chess.Board()
    original_fen = board.fen()
    legal_moves = sorted(board.legal_moves, key=lambda move: move.uci())

    scores = evaluator.score_moves([(board, legal_moves)])[0]
    move = engine.play(board)

    np.testing.assert_array_equal(scores, np.full(len(legal_moves), 0.5, dtype=np.float32))
    assert move == legal_moves[0]
    assert board.fen() == original_fen
