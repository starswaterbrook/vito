from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch
from confection import Config

from src.model.train import model_kwargs_from_config


def checkpoint_overrides(
    checkpoint: Path,
    config: Config,
) -> dict[str, int | float]:
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint_data, Mapping):
        message = "Checkpoint metadata is invalid"
        raise TypeError(message)

    saved_hyperparameters = checkpoint_data.get("hyper_parameters", {})
    if not isinstance(saved_hyperparameters, Mapping):
        message = "Checkpoint hyperparameters are invalid"
        raise TypeError(message)

    configured_values = model_kwargs_from_config(config)
    return {
        name: cast("int | float", value)
        for name, value in configured_values.items()
        if name not in saved_hyperparameters
    }
