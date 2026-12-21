from collections.abc import Sequence
from typing import IO, Literal

from _typeshed import StrPath

from .lib import Buffer, NativeFile, Table, _Weakrefable

class FeatherError(Exception): ...

def write_feather(
    table: Table,
    dest: StrPath | IO | NativeFile,
    compression: Literal["zstd", "lz4", "uncompressed"] | None = None,
    compression_level: int | None = None,
    chunksize: int | None = None,
    version: Literal[1, 2] = 2,
) -> None: ...

class FeatherReader(_Weakrefable):
    def __init__(
        self,
        source: StrPath | IO | NativeFile | Buffer,
        use_memory_map: bool,
        use_threads: bool,
    ) -> None: ...
    @property
    def version(self) -> int: ...
    def read(self) -> Table: ...
    def read_indices(self, indices: Sequence[int]) -> Table: ...
    def read_names(self, names: Sequence[str]) -> Table: ...
