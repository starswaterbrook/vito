from typing import override

import chess
import numpy as np
import pytorch_lightning as pl
import torch

from src.core import BagReader
from src.core.position_codec import PositionCodec
from src.core.types import Float32Array


class ChessDataset(torch.utils.data.Dataset[tuple[Float32Array, np.int64, np.float32]]):
    def __init__(
        self,
        bag_pattern: str,
        position_codec: PositionCodec,
        shard_cache_size: int = 2,
    ) -> None:
        self.reader = BagReader(bag_pattern, shard_cache_size=shard_cache_size)
        self.position_codec = position_codec
        self._board: chess.Board | None = None

    def __len__(self) -> int:
        return len(self.reader)

    @override
    def __getitem__(self, idx: int) -> tuple[Float32Array, np.int64, np.float32]:
        fen, move, value = self.reader.read_record(idx)
        if self._board is None:
            self._board = chess.Board()
        self._board.set_fen(fen)
        board = self._board
        position_tensor = self.position_codec.encode(board)
        move_id = self.position_codec.uci_to_index(move)
        return position_tensor, np.int64(move_id), np.float32(value)


class ChessDataModule(pl.LightningDataModule):
    def __init__(  # noqa: PLR0913
        self,
        bag_pattern: str,
        position_codec: PositionCodec,
        batch_size: int,
        num_workers: int,
        prefetch_factor: int,
        shard_cache_size: int,
        num_steps: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.bag_pattern = bag_pattern
        self.position_codec = position_codec
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.shard_cache_size = shard_cache_size
        self.num_steps = num_steps
        self.seed = seed
        self.train_dataset: ChessDataset | None = None

    @override
    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ChessDataset(
            self.bag_pattern,
            self.position_codec,
            shard_cache_size=self.shard_cache_size,
        )

    @override
    def train_dataloader(
        self,
    ) -> torch.utils.data.DataLoader[tuple[Float32Array, np.int64, np.float32]]:
        if self.train_dataset is None:
            message = "setup() must be called before train_dataloader()."
            raise RuntimeError(message)

        num_samples = self.num_steps * self.batch_size
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        worker_generator = torch.Generator()
        worker_generator.manual_seed(self.seed)
        sampler = torch.utils.data.RandomSampler(
            self.train_dataset,
            replacement=True,
            num_samples=num_samples,
            generator=generator,
        )

        if self.num_workers > 0:
            return torch.utils.data.DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=True,
                generator=worker_generator,
                prefetch_factor=self.prefetch_factor,
                persistent_workers=True,
            )

        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            generator=worker_generator,
        )
