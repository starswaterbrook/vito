from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import numpy as np
import pytest

import src.model.train as training
from src.core.config import load_config


@pytest.mark.parametrize(
    ("precision", "accelerator", "cuda_available", "expected"),
    [
        ("auto", "auto", True, "16-mixed"),
        ("auto", "auto", False, "32-true"),
        ("auto", "cpu", True, "32-true"),
        ("auto", "mps", True, "32-true"),
        ("bf16-mixed", "auto", True, "bf16-mixed"),
    ],
)
def test_resolve_precision(
    precision: Literal["auto", "bf16-mixed"],
    accelerator: Literal["auto", "cpu", "mps"],
    cuda_available: bool,
    expected: Literal["16-mixed", "32-true", "bf16-mixed"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    is_available = MagicMock(
        spec=training.torch.cuda.is_available,
        return_value=cuda_available,
    )
    monkeypatch.setattr(training.torch.cuda, "is_available", is_available)

    assert training._resolve_precision(precision, accelerator) == expected

    if precision == "auto" and accelerator not in {"cpu", "mps"}:
        is_available.assert_called_once_with()
    else:
        is_available.assert_not_called()


def _validation_config() -> dict[str, dict[str, object]]:
    return {
        "codec": {},
        "model": {
            "input_dim": 18,
            "move_vocab_size": 1968,
        },
        "training": {
            "seed": 42,
            "matmul_precision": "high",
        },
    }


@pytest.mark.parametrize(
    ("setting", "invalid_value"),
    [
        ("input_dim", 17),
        ("move_vocab_size", 100),
    ],
)
def test_model_dimensions_must_match_codec(
    setting: Literal["input_dim", "move_vocab_size"],
    invalid_value: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _validation_config()
    config["model"][setting] = invalid_value
    codec = MagicMock(spec=training.PositionCodec)
    codec.encode.return_value = np.zeros((64, 18), dtype=np.float32)
    codec.moves = tuple(range(1968))
    position_codec = MagicMock(spec=training.PositionCodec, return_value=codec)
    monkeypatch.setattr(training, "PositionCodec", position_codec)
    monkeypatch.setattr(
        training.pl,
        "seed_everything",
        MagicMock(spec=training.pl.seed_everything),
    )
    monkeypatch.setattr(
        training.torch,
        "set_float32_matmul_precision",
        MagicMock(spec=training.torch.set_float32_matmul_precision),
    )

    with pytest.raises(ValueError, match=setting):
        training.run_training(config, "records.bag")

    position_codec.assert_called_once_with(config["codec"])


def test_training_wires_wandb_and_checkpoint_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config()
    resume_checkpoint = Path("checkpoints/resume.ckpt")
    codec = MagicMock(spec=training.PositionCodec)
    codec.encode.return_value = np.zeros((64, 18), dtype=np.float32)
    codec.moves = tuple(range(1968))
    position_codec = MagicMock(spec=training.PositionCodec, return_value=codec)
    data_module = MagicMock(spec=training.ChessDataModule)
    model = MagicMock(spec=training.Chessformer)
    model_class = MagicMock(spec=training.Chessformer, return_value=model)
    checkpoint_callback = MagicMock(spec=training.ModelCheckpoint)
    lr_monitor = MagicMock(spec=training.LearningRateMonitor)
    wandb_logger = MagicMock(spec=training.WandbLogger)
    trainer_class = MagicMock(spec=training.pl.Trainer)

    monkeypatch.setattr(training.pl, "seed_everything", MagicMock())
    monkeypatch.setattr(training.torch, "set_float32_matmul_precision", MagicMock())
    monkeypatch.setattr(training, "PositionCodec", position_codec)
    monkeypatch.setattr(training, "ChessDataModule", data_module)
    monkeypatch.setattr(training, "Chessformer", model_class)
    monkeypatch.setattr(training, "ModelCheckpoint", checkpoint_callback)
    monkeypatch.setattr(training, "LearningRateMonitor", lr_monitor)
    monkeypatch.setattr(training, "WandbLogger", wandb_logger)
    monkeypatch.setattr(training.pl, "Trainer", trainer_class)

    training.run_training(config, "records.bag", resume_checkpoint)

    checkpoint_callback.assert_called_once_with(
        dirpath="checkpoints",
        filename="chessformer-{step:06d}-{train_loss:.4f}",
        save_top_k=3,
        save_last=True,
        save_on_exception=True,
        monitor="train_loss",
        mode="min",
        every_n_train_steps=1000,
    )
    wandb_logger.assert_called_once_with(
        project="vito",
        save_dir="wandb",
        log_model="all",
        checkpoint_name="chessformer",
        config={
            "bag_pattern": "records.bag",
            "model": dict(config["model"]),
            "training": dict(config["training"]),
            "codec": dict(config["codec"]),
        },
    )
    trainer_kwargs = trainer_class.call_args.kwargs
    assert trainer_kwargs["logger"] is wandb_logger.return_value
    assert trainer_kwargs["callbacks"] == [
        checkpoint_callback.return_value,
        lr_monitor.return_value,
    ]
    trainer_class.return_value.fit.assert_called_once_with(
        model,
        datamodule=data_module.return_value,
        ckpt_path=resume_checkpoint,
    )
