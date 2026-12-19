import logging
from pathlib import Path
from typing import Any, TypedDict, cast

import chess
import pytorch_lightning as pl
import torch
from confection import Config
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.core.position_codec import PositionCodec
from src.model.chessformer import Chessformer
from src.model.data import ChessDataModule

logger = logging.getLogger("Training")


class ModelKwargs(TypedDict):
    input_dim: int
    move_vocab_size: int
    num_value_bins: int
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    loss_sigma: float
    learning_rate: float
    optimizer_beta1: float
    optimizer_beta2: float
    optimizer_epsilon: float


def model_kwargs_from_config(config: Config) -> ModelKwargs:
    model_config = config["model"]
    training_config = config["training"]
    return {
        "input_dim": model_config["input_dim"],
        "move_vocab_size": model_config["move_vocab_size"],
        "num_value_bins": model_config["num_value_bins"],
        "d_model": model_config["d_model"],
        "nhead": model_config["nhead"],
        "num_layers": model_config["num_layers"],
        "dim_feedforward": model_config["dim_feedforward"],
        "loss_sigma": training_config["loss_sigma"],
        "learning_rate": training_config["learning_rate"],
        "optimizer_beta1": training_config["optimizer_beta1"],
        "optimizer_beta2": training_config["optimizer_beta2"],
        "optimizer_epsilon": training_config["optimizer_epsilon"],
    }


def run_training(
    config: Config,
    bag_pattern: str,
    resume_checkpoint: Path | None = None,
) -> None:
    model_config = config["model"]
    training_config = config["training"]
    seed = training_config["seed"]

    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision(training_config["matmul_precision"])

    position_codec = PositionCodec(config["codec"])
    feature_count = position_codec.encode(chess.Board()).shape[-1]
    if model_config["input_dim"] != feature_count:
        message = "model input_dim does not match position codec features"
        raise ValueError(message)
    if model_config["move_vocab_size"] != len(position_codec.moves):
        message = "model move_vocab_size does not match position codec"
        raise ValueError(message)

    datamodule = ChessDataModule(
        bag_pattern=bag_pattern,
        position_codec=position_codec,
        batch_size=training_config["batch_size"],
        num_workers=training_config["num_workers"],
        prefetch_factor=training_config["prefetch_factor"],
        shard_cache_size=training_config["shard_cache_size"],
        num_steps=training_config["max_steps"],
        seed=seed,
    )

    model: pl.LightningModule = Chessformer(**model_kwargs_from_config(config))

    if training_config["compile"]:
        logger.info("Compiling model for maximum throughput")
        model = cast("pl.LightningModule", torch.compile(model))

    checkpoint_callback = ModelCheckpoint(
        dirpath=training_config["checkpoint_dir"],
        filename=training_config["checkpoint_filename"],
        save_top_k=training_config["checkpoint_save_top_k"],
        save_last=training_config["checkpoint_save_last"],
        save_on_exception=training_config["checkpoint_save_on_exception"],
        monitor="train_loss",
        mode="min",
        every_n_train_steps=training_config["checkpoint_every_n_steps"],
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    wandb_config = config["wandb"]
    wandb_logger = WandbLogger(
        project=wandb_config["project"],
        save_dir=wandb_config["save_dir"],
        log_model=wandb_config["log_model"],
        checkpoint_name="chessformer",
        config={
            "bag_pattern": bag_pattern,
            "model": dict(model_config),
            "training": dict(training_config),
            "codec": dict(config["codec"]),
        },
    )
    precision = _resolve_precision(training_config["precision"], training_config["accelerator"])

    trainer = pl.Trainer(
        max_steps=training_config["max_steps"],
        accelerator=training_config["accelerator"],
        devices=training_config["devices"],
        precision=cast("Any", precision),
        logger=wandb_logger,
        callbacks=[checkpoint_callback, lr_monitor],
        log_every_n_steps=training_config["log_every_n_steps"],
        profiler=training_config["profiler"],
    )
    trainer.fit(model, datamodule=datamodule, ckpt_path=resume_checkpoint)


def _resolve_precision(precision: str, accelerator: str) -> str:
    if precision != "auto":
        return precision
    if accelerator in {"cpu", "mps"}:
        return "32-true"
    return "16-mixed" if torch.cuda.is_available() else "32-true"
