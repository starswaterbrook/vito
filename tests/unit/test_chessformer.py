import math
from unittest.mock import MagicMock

import pytest
import torch

from src.model.chessformer import Chessformer


def test_model_dimension_must_be_divisible_by_head_count() -> None:
    with pytest.raises(ValueError, match="d_model must be divisible by nhead"):
        Chessformer(
            input_dim=3,
            move_vocab_size=4,
            num_value_bins=3,
            d_model=5,
            nhead=2,
            num_layers=0,
            dim_feedforward=4,
            loss_sigma=0.1,
            learning_rate=0.001,
            optimizer_beta1=0.9,
            optimizer_beta2=0.98,
            optimizer_epsilon=1e-7,
        )


def test_training_loss_matches_analytic_gaussian_cross_entropy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_two = math.log(2.0)
    model = Chessformer(
        input_dim=3,
        move_vocab_size=4,
        num_value_bins=3,
        d_model=2,
        nhead=1,
        num_layers=0,
        dim_feedforward=4,
        loss_sigma=1 / math.sqrt(8 * log_two),
        learning_rate=0.001,
        optimizer_beta1=0.9,
        optimizer_beta2=0.98,
        optimizer_epsilon=1e-7,
    ).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.value_bin_head.net[-1].bias.copy_(
            torch.tensor((log_two, 0.0, 0.0), dtype=torch.float64)
        )
    log = MagicMock(spec=model.log)
    monkeypatch.setattr(model, "log", log)

    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
        torch.zeros((1, 64, 3), dtype=torch.float64),
        torch.zeros(1, dtype=torch.long),
        torch.tensor((0.5,), dtype=torch.float64),
    )
    loss = model.training_step(batch, 0)
    expected = torch.tensor(7 * log_two / 4, dtype=torch.float32)

    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)
    log.assert_called_once_with("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
