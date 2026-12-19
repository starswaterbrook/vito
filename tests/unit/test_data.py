from unittest.mock import MagicMock

import torch

from src.core.position_codec import PositionCodec
from src.model.data import ChessDataModule


def test_dataloader_sampling_is_deterministic() -> None:
    loaders: list[torch.utils.data.DataLoader] = []
    for _ in range(2):
        data_module_instance = ChessDataModule(
            bag_pattern="records.bag",
            position_codec=MagicMock(spec=PositionCodec),
            batch_size=2,
            num_workers=0,
            prefetch_factor=2,
            shard_cache_size=2,
            num_steps=3,
            seed=42,
        )
        data_module_instance.train_dataset = torch.utils.data.TensorDataset(torch.arange(10))
        loaders.append(data_module_instance.train_dataloader())

    first_indices = list(loaders[0].sampler)
    second_indices = list(loaders[1].sampler)
    assert first_indices == second_indices
    assert len(first_indices) == 6
    assert len(loaders[0]) == 3
    assert loaders[0].sampler.generator.initial_seed() == 42
    assert loaders[0].generator.initial_seed() == 42
    assert loaders[0].sampler.generator is not loaders[0].generator
    assert loaders[0].prefetch_factor is None
    assert not loaders[0].persistent_workers
