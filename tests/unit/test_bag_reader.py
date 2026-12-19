import pickle
import struct
from pathlib import Path
from typing import cast

import chess
import pytest
from apache_beam import coders

from src.core.bag_reader import BagReader


def _write_bag(path: Path, records: list[bytes]) -> None:
    payload = b"".join(records)
    offset = 0
    limits: list[bytes] = []
    for record in records:
        offset += len(record)
        limits.append(struct.pack("<q", offset))
    path.write_bytes(payload + b"".join(limits))


def _record_coder() -> coders.TupleCoder:
    return coders.TupleCoder((coders.StrUtf8Coder(), coders.StrUtf8Coder(), coders.FloatCoder()))


def test_raw_decoded_and_pickled_record_access(tmp_path: Path) -> None:
    record = (chess.STARTING_FEN, "e2e4", 0.75)
    encoded = _record_coder().encode(record)
    path = tmp_path / "records.bag"
    _write_bag(path, [encoded])

    reader = BagReader(str(path))

    assert reader[0] == encoded
    assert reader[-1] == encoded
    fen, move, value = reader.read_record(0)
    assert (fen, move) == record[:2]
    assert value == pytest.approx(record[2])

    restored = cast("BagReader", pickle.loads(pickle.dumps(reader)))  # noqa: S301
    assert restored.read_record(0) == reader.read_record(0)


def test_shard_pattern_uses_count_and_zero_based_indices(tmp_path: Path) -> None:
    coder = _record_coder()
    records: list[tuple[str, str, float]] = [
        (chess.STARTING_FEN, "e2e4", 0.1),
        (chess.STARTING_FEN, "d2d4", 0.2),
        (chess.STARTING_FEN, "g1f3", 0.3),
    ]
    for index, record in enumerate(records):
        path = tmp_path / f"action_value-{index:05d}-of-00003_data.bag"
        _write_bag(path, [coder.encode(record)])

    reader = BagReader(str(tmp_path / "action_value@3_data.bag"))

    assert len(reader) == len(records)
    for index, expected in enumerate(records):
        fen, move, value = reader.read_record(index)
        assert (fen, move) == expected[:2]
        assert value == pytest.approx(expected[2])
    assert reader.read_record(-1)[1] == "g1f3"
