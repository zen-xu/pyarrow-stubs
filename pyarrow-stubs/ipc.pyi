from collections.abc import Mapping
from io import IOBase

import pandas as pd

from _typeshed import StrPath
from pyarrow import lib
from pyarrow._stubs_typing import SupportPyBuffer
from pyarrow.lib import (
    Alignment,
    IpcReadOptions,
    IpcWriteOptions,
    KeyValueMetadata,
    Message,
    MessageReader,
    MetadataVersion,
    ReadStats,
    RecordBatchReader,
    WriteStats,
    _ReadPandasMixin,
    get_record_batch_size,
    get_tensor_size,
    read_message,
    read_record_batch,
    read_schema,
    read_tensor,
    write_tensor,
)

class RecordBatchStreamReader(lib._RecordBatchStreamReader):
    def __init__(
        self,
        source: StrPath | SupportPyBuffer | lib.NativeFile | IOBase,
        *,
        options: IpcReadOptions | None = None,
        memory_pool: lib.MemoryPool | None = None,
    ) -> None: ...

class RecordBatchStreamWriter(lib._RecordBatchStreamWriter):
    def __init__(
        self,
        sink: StrPath | lib.NativeFile | IOBase,
        schema: lib.Schema,
        *,
        options: IpcWriteOptions | None = None,
    ) -> None: ...

class RecordBatchFileReader(lib._RecordBatchFileReader):
    def __init__(
        self,
        source: StrPath | SupportPyBuffer | lib.NativeFile | IOBase,
        footer_offset: int | None = None,
        *,
        options: IpcReadOptions | None = None,
        memory_pool: lib.MemoryPool | None = None,
    ) -> None: ...

class RecordBatchFileWriter(lib._RecordBatchFileWriter):
    def __init__(
        self,
        sink: StrPath | lib.NativeFile | IOBase,
        schema: lib.Schema,
        *,
        options: IpcWriteOptions | None = None,
        metadata: KeyValueMetadata | Mapping[str, str] | Mapping[bytes, bytes] | None = None,
    ) -> None: ...

def new_stream(
    sink: StrPath | lib.NativeFile | IOBase,
    schema: lib.Schema,
    *,
    options: IpcWriteOptions | None = None,
) -> RecordBatchStreamWriter: ...
def open_stream(
    source: StrPath | SupportPyBuffer | lib.NativeFile | IOBase,
    *,
    options: IpcReadOptions | None = None,
    memory_pool: lib.MemoryPool | None = None,
) -> RecordBatchStreamReader: ...
def new_file(
    sink: StrPath | lib.NativeFile | IOBase,
    schema: lib.Schema,
    *,
    options: IpcWriteOptions | None = None,
    metadata: KeyValueMetadata | Mapping[str, str] | Mapping[bytes, bytes] | None = None,
) -> RecordBatchFileWriter: ...
def open_file(
    source: StrPath | SupportPyBuffer | lib.NativeFile | IOBase,
    footer_offset: int | None = None,
    *,
    options: IpcReadOptions | None = None,
    memory_pool: lib.MemoryPool | None = None,
) -> RecordBatchFileReader: ...
def serialize_pandas(
    df: pd.DataFrame, *, nthreads: int | None = None, preserve_index: bool | None = None
) -> lib.Buffer: ...
def deserialize_pandas(buf: SupportPyBuffer, *, use_threads: bool = True) -> pd.DataFrame: ...

__all__ = [
    "Alignment",
    "IpcReadOptions",
    "IpcWriteOptions",
    "Message",
    "MessageReader",
    "MetadataVersion",
    "ReadStats",
    "RecordBatchFileReader",
    "RecordBatchFileWriter",
    "RecordBatchReader",
    "RecordBatchStreamReader",
    "RecordBatchStreamWriter",
    "WriteStats",
    "_ReadPandasMixin",
    "deserialize_pandas",
    "get_record_batch_size",
    "get_tensor_size",
    "new_file",
    "new_stream",
    "open_file",
    "open_stream",
    "read_message",
    "read_record_batch",
    "read_schema",
    "read_tensor",
    "serialize_pandas",
    "write_tensor",
]
