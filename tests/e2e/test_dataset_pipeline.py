import struct
from pathlib import Path

import chess
import pytest
import torch
from apache_beam import coders

from src.core.config import load_config
from src.core.position_codec import PositionCodec
from src.model.data import ChessDataModule

pytestmark = pytest.mark.e2e


def _write_bag(path: Path, records: list[bytes]) -> None:
    payload = b"".join(records)
    offset = 0
    limits: list[bytes] = []
    for record in records:
        offset += len(record)
        limits.append(struct.pack("<q", offset))
    path.write_bytes(payload + b"".join(limits))


def test_bag_records_flow_through_dataset_and_dataloader(tmp_path: Path) -> None:
    coder = coders.TupleCoder((coders.StrUtf8Coder(), coders.StrUtf8Coder(), coders.FloatCoder()))
    records: list[tuple[str, str, float]] = [
        (chess.STARTING_FEN, "e2e4", 0.25),
        (chess.STARTING_FEN, "d2d4", 0.75),
    ]
    bag_path = tmp_path / "records.bag"
    _write_bag(bag_path, [coder.encode(record) for record in records])
    position_codec = PositionCodec(load_config()["codec"])
    data_module = ChessDataModule(
        bag_pattern=str(bag_path),
        position_codec=position_codec,
        batch_size=2,
        num_workers=0,
        prefetch_factor=2,
        shard_cache_size=1,
        num_steps=1,
        seed=42,
    )

    data_module.setup("fit")
    positions, move_ids, values = next(iter(data_module.train_dataloader()))

    assert positions.shape == (2, 64, 18)
    assert positions.dtype == torch.float32
    assert move_ids.dtype == torch.int64
    assert values.dtype == torch.float32
    expected_move_ids: set[int] = {
        position_codec.uci_to_index("e2e4"),
        position_codec.uci_to_index("d2d4"),
    }
    assert set(move_ids.tolist()) <= expected_move_ids
    assert set(values.tolist()) <= {0.25, 0.75}
