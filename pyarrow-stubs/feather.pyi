from collections.abc import Sequence
from typing import IO, Literal

import pandas as pd

from _typeshed import StrPath
from pyarrow._feather import FeatherError
from pyarrow.lib import Buffer, ChunkedArray, NativeFile, Schema, Table

__all__ = [
    "FeatherDataset",
    "FeatherError",
    "check_chunked_overflow",
    "read_feather",
    "read_table",
    "write_feather",
]

class FeatherDataset:
    paths: Sequence[StrPath]
    validate_schema: bool
    schema: Schema

    def __init__(self, path_or_paths: Sequence[StrPath], validate_schema: bool = True) -> None: ...
    def read_table(self, columns: Sequence[str] | Sequence[int] | None = None) -> Table: ...
    def validate_schemas(self, piece: StrPath, table: Table) -> None: ...
    def read_pandas(
        self, columns: Sequence[str] | Sequence[int] | None = None, use_threads: bool = True
    ) -> pd.DataFrame: ...

def check_chunked_overflow(name: str, col: ChunkedArray) -> None: ...
def write_feather(
    df: pd.DataFrame | Table,
    dest: StrPath | IO | NativeFile,
    compression: Literal["zstd", "lz4", "uncompressed"] | None = None,
    compression_level: int | None = None,
    chunksize: int | None = None,
    version: Literal[1, 2] = 2,
) -> None: ...
def read_feather(
    source: StrPath | IO | NativeFile | Buffer,
    columns: Sequence[str] | Sequence[int] | None = None,
    use_threads: bool = True,
    memory_map: bool = False,
    **kwargs,
) -> pd.DataFrame: ...
def read_table(
    source: StrPath | IO | NativeFile | Buffer,
    columns: Sequence[str] | Sequence[int] | None = None,
    memory_map: bool = False,
    use_threads: bool = True,
) -> Table: ...
