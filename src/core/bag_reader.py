import bisect
import itertools
import mmap
import os
import re
import struct
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import SupportsIndex, TypedDict

import zstandard as zstd
from apache_beam import coders

type ActionValueRecord = tuple[str, str, float]


class _BagReaderState(TypedDict):
    _filename: str
    _separate_limits: bool
    _decompress: bool | None
    _shard_cache_size: int


def _make_processor(filename: str, decompress: bool | None) -> Callable[[bytes], bytes]:
    if decompress or (decompress is None and filename.endswith(".bagz")):
        return lambda data: zstd.decompress(data) if data else data
    return lambda data: data


def _count_records(filename: str, separate_limits: bool) -> int:
    path = Path(filename)
    if separate_limits:
        limits_path = path.with_name(f"limits.{path.name}")
        try:
            index_size = limits_path.stat().st_size
        except FileNotFoundError as exc:
            message = f"Missing limits file: {limits_path}"
            raise FileNotFoundError(message) from exc
        if index_size % 8 != 0:
            message = "Bag index size is not aligned"
            raise ValueError(message)
        return index_size // 8

    try:
        file_size = path.stat().st_size
    except FileNotFoundError as exc:
        message = f"Missing bag file: {filename}"
        raise FileNotFoundError(message) from exc
    if file_size == 0:
        return 0
    if file_size < 8:
        message = "Bag file too small"
        raise ValueError(message)
    with path.open("rb") as handle:
        handle.seek(-8, os.SEEK_END)
        (index_start,) = struct.unpack("<Q", handle.read(8))
    if index_start > file_size:
        message = "Bag index start is out of bounds"
        raise ValueError(message)
    index_size = file_size - index_start
    if index_size % 8 != 0:
        message = "Bag index size is not aligned"
        raise ValueError(message)
    return index_size // 8


class BagFileReader(Sequence[bytes]):
    def __init__(
        self,
        filename: str,
        *,
        separate_limits: bool = False,
        decompress: bool | None = None,
    ) -> None:
        self._process = _make_processor(filename, decompress)
        self._filename = filename

        self._records: mmap.mmap | bytes
        fd = os.open(filename, os.O_RDONLY)
        try:
            self._records = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            file_size = self._records.size()
        except ValueError:
            self._records = b""
            file_size = 0
        finally:
            os.close(fd)

        self._limits: mmap.mmap | bytes
        if separate_limits:
            path = Path(filename)
            limits_path = path.with_name(f"limits.{path.name}")
            fd = os.open(limits_path, os.O_RDONLY)
            try:
                self._limits = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                index_size = self._limits.size()
            except ValueError:
                self._limits = b""
                index_size = 0
            finally:
                os.close(fd)
            index_start = 0
        else:
            if 0 < file_size < 8:
                message = "Bag file too small"
                raise ValueError(message)
            self._limits = self._records
            if file_size:
                (index_start,) = struct.unpack("<Q", self._records[-8:])
            else:
                index_start = 0
            if file_size < index_start:
                message = "Bag index start is out of bounds"
                raise ValueError(message)
            index_size = file_size - index_start

        if index_size % 8 != 0:
            message = "Bag index size is not aligned"
            raise ValueError(message)
        self._num_records = index_size // 8
        self._limits_start = index_start

    def __len__(self) -> int:
        return self._num_records

    def __getitem__(self, index: SupportsIndex) -> bytes:  # type: ignore[override]
        i = index.__index__()
        if i < 0:
            i += self._num_records
        if not 0 <= i < self._num_records:
            message = "Bag reader index out of range"
            raise IndexError(message)
        end = i * 8 + self._limits_start
        if i:
            start, stop = struct.unpack("<2q", self._limits[end - 8 : end + 8])
        else:
            start = 0
            (stop,) = struct.unpack("<q", self._limits[end : end + 8])
        return self._process(self._records[start:stop])

    def close(self) -> None:
        if isinstance(self._records, mmap.mmap):
            self._records.close()
        if self._limits is not self._records and isinstance(self._limits, mmap.mmap):
            self._limits.close()


class BagShardReader(Sequence[bytes]):
    def __init__(
        self,
        filename: str,
        *,
        separate_limits: bool = False,
        decompress: bool | None = None,
        shard_cache_size: int = 4,
    ) -> None:
        match = re.search(r"@(\d+)", filename)
        if not match:
            message = "Shard filename must contain @N"
            raise ValueError(message)
        num_files = int(match.group(1))
        if num_files <= 0:
            message = "Shard count must be > 0"
            raise ValueError(message)
        if num_files >= 100_000:
            message = "Shard count too large"
            raise ValueError(message)

        self._paths = [
            re.sub(r"@(\d+)", f"-{idx:05d}-of-{num_files:05d}", filename)
            for idx in range(num_files)
        ]
        self._lengths = [_count_records(path, separate_limits) for path in self._paths]
        self._accum = tuple(itertools.accumulate(self._lengths))
        self._total_records = sum(self._lengths)
        self._separate_limits = separate_limits
        self._decompress = decompress
        self._cache_size = int(shard_cache_size)
        self._cache: OrderedDict[int, BagFileReader] = OrderedDict()

    def __len__(self) -> int:
        return self._total_records

    def _open_reader(self, seqn: int) -> BagFileReader:
        return BagFileReader(
            filename=self._paths[seqn],
            separate_limits=self._separate_limits,
            decompress=self._decompress,
        )

    def _get_reader(self, seqn: int) -> BagFileReader:
        if self._cache_size <= 0:
            return self._open_reader(seqn)
        reader = self._cache.get(seqn)
        if reader is not None:
            self._cache.move_to_end(seqn)
            return reader
        reader = self._open_reader(seqn)
        self._cache[seqn] = reader
        self._cache.move_to_end(seqn)
        if len(self._cache) > self._cache_size:
            _, evicted = self._cache.popitem(last=False)
            evicted.close()
        return reader

    def __getitem__(self, index: SupportsIndex) -> bytes:  # type: ignore[override]
        index = index.__index__()
        if self._total_records == 0:
            message = "Bag shard index out of range"
            raise IndexError(message)
        if index < 0:
            index += self._total_records
        if not 0 <= index < self._total_records:
            message = "Bag shard index out of range"
            raise IndexError(message)
        seqn = bisect.bisect_left(self._accum, index + 1)
        if seqn:
            index -= self._accum[seqn - 1]
        reader = self._get_reader(seqn)
        if self._cache_size <= 0:
            try:
                return reader[index]
            finally:
                reader.close()
        return reader[index]


class BagReader(Sequence[bytes]):
    _record_coder = coders.TupleCoder(
        (coders.StrUtf8Coder(), coders.StrUtf8Coder(), coders.FloatCoder())
    )

    def __init__(
        self,
        filename: str,
        *,
        separate_limits: bool = False,
        decompress: bool | None = None,
        shard_cache_size: int = 4,
    ) -> None:
        self._filename = filename
        self._separate_limits = separate_limits
        self._decompress = decompress
        self._shard_cache_size = shard_cache_size
        self._reader = self._build_reader()

    def __len__(self) -> int:
        return len(self._reader)

    def __getitem__(self, index: SupportsIndex) -> bytes:  # type: ignore[override]
        return self._reader[index.__index__()]

    def read_record(self, index: SupportsIndex) -> ActionValueRecord:
        fen, move, value = self._record_coder.decode(self[index])
        return fen, move, value

    def __getstate__(self) -> _BagReaderState:
        return {
            "_filename": self._filename,
            "_separate_limits": self._separate_limits,
            "_decompress": self._decompress,
            "_shard_cache_size": self._shard_cache_size,
        }

    def __setstate__(self, state: _BagReaderState) -> None:
        self.__dict__.update(state)
        self._reader = self._build_reader()

    def _build_reader(self) -> Sequence[bytes]:
        filename = self._filename
        match = re.search(r"@(\d+)", filename)
        if match and int(match.group(1)) != 0:
            return BagShardReader(
                filename=filename,
                separate_limits=self._separate_limits,
                decompress=self._decompress,
                shard_cache_size=self._shard_cache_size,
            )
        if match:
            filename = re.sub(r"@(\d+)", "", filename)
        return BagFileReader(
            filename=filename,
            separate_limits=self._separate_limits,
            decompress=self._decompress,
        )
