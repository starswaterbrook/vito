from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

import src.model.checkpoint as checkpoint_loading

MODEL_CONFIG: dict[str, int] = {
    "input_dim": 18,
    "move_vocab_size": 1968,
    "num_value_bins": 128,
    "d_model": 384,
    "nhead": 12,
    "num_layers": 12,
    "dim_feedforward": 256,
}
TRAINING_CONFIG: dict[str, float] = {
    "loss_sigma": 0.05,
    "learning_rate": 0.0005,
    "optimizer_beta1": 0.9,
    "optimizer_beta2": 0.98,
    "optimizer_epsilon": 0.0000001,
}


def _config() -> dict[str, dict[str, int | float]]:
    return {"model": MODEL_CONFIG, "training": TRAINING_CONFIG}


def test_complete_metadata_yields_no_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "model.ckpt"
    saved_hyperparameters = MODEL_CONFIG | TRAINING_CONFIG
    load_checkpoint = MagicMock(
        spec=torch.load,
        return_value={"hyper_parameters": saved_hyperparameters},
    )
    monkeypatch.setattr(torch, "load", load_checkpoint)

    overrides = checkpoint_loading.checkpoint_overrides(checkpoint, _config())

    assert overrides == {}
    load_checkpoint.assert_called_once_with(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )


def test_incomplete_legacy_metadata_yields_seven_configured_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "legacy.ckpt"
    saved_hyperparameters = {
        "input_dim": 18,
        "d_model": 384,
        "nhead": 12,
        "num_layers": 12,
        "dim_feedforward": 256,
    }
    load_checkpoint = MagicMock(
        spec=torch.load,
        return_value={"hyper_parameters": saved_hyperparameters},
    )
    monkeypatch.setattr(torch, "load", load_checkpoint)

    overrides = checkpoint_loading.checkpoint_overrides(checkpoint, _config())

    assert overrides == {
        "move_vocab_size": 1968,
        "num_value_bins": 128,
        "loss_sigma": 0.05,
        "learning_rate": 0.0005,
        "optimizer_beta1": 0.9,
        "optimizer_beta2": 0.98,
        "optimizer_epsilon": 0.0000001,
    }
    assert len(overrides) == 7
