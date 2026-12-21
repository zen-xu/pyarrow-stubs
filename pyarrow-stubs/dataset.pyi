from collections.abc import Callable, Iterable, Sequence
from typing import Literal, TypeAlias, overload

from _typeshed import StrPath
from pyarrow._dataset import (
    CsvFileFormat,
    CsvFragmentScanOptions,
    Dataset,
    DatasetFactory,
    DirectoryPartitioning,
    FeatherFileFormat,
    FileFormat,
    FileFragment,
    FilenamePartitioning,
    FileSystemDataset,
    FileSystemDatasetFactory,
    FileSystemFactoryOptions,
    FileWriteOptions,
    Fragment,
    FragmentScanOptions,
    HivePartitioning,
    InMemoryDataset,
    IpcFileFormat,
    IpcFileWriteOptions,
    JsonFileFormat,
    JsonFragmentScanOptions,
    Partitioning,
    PartitioningFactory,
    Scanner,
    TaggedRecordBatch,
    UnionDataset,
    UnionDatasetFactory,
    WrittenFile,
    get_partition_keys,
)
from pyarrow._dataset_orc import OrcFileFormat
from pyarrow._dataset_parquet import (
    ParquetDatasetFactory,
    ParquetFactoryOptions,
    ParquetFileFormat,
    ParquetFileFragment,
    ParquetFileWriteOptions,
    ParquetFragmentScanOptions,
    ParquetReadOptions,
    RowGroupInfo,
)
from pyarrow._dataset_parquet_encryption import (
    ParquetDecryptionConfig,
    ParquetEncryptionConfig,
)
from pyarrow.compute import Expression, field, scalar
from pyarrow.lib import Array, RecordBatch, RecordBatchReader, Schema, Table

from ._fs import FileInfo, SupportedFileSystem

_orc_available: bool
_parquet_available: bool

__all__ = [
    "CsvFileFormat",
    "CsvFragmentScanOptions",
    "Dataset",
    "DatasetFactory",
    "DirectoryPartitioning",
    "FeatherFileFormat",
    "FileFormat",
    "FileFragment",
    "FilenamePartitioning",
    "FileSystemDataset",
    "FileSystemDatasetFactory",
    "FileSystemFactoryOptions",
    "FileWriteOptions",
    "Fragment",
    "FragmentScanOptions",
    "HivePartitioning",
    "InMemoryDataset",
    "IpcFileFormat",
    "IpcFileWriteOptions",
    "JsonFileFormat",
    "JsonFragmentScanOptions",
    "Partitioning",
    "PartitioningFactory",
    "Scanner",
    "TaggedRecordBatch",
    "UnionDataset",
    "UnionDatasetFactory",
    "WrittenFile",
    "get_partition_keys",
    # Orc
    "OrcFileFormat",
    # Parquet
    "ParquetDatasetFactory",
    "ParquetFactoryOptions",
    "ParquetFileFormat",
    "ParquetFileFragment",
    "ParquetFileWriteOptions",
    "ParquetFragmentScanOptions",
    "ParquetReadOptions",
    "RowGroupInfo",
    # Parquet Encryption
    "ParquetDecryptionConfig",
    "ParquetEncryptionConfig",
    # Compute
    "Expression",
    "field",
    "scalar",
    # Dataset
    "dataset",
    "partitioning",
    "parquet_dataset",
    "write_dataset",
]

_DatasetFormat: TypeAlias = Literal["parquet", "ipc", "arrow", "feather", "csv", "json", "orc"]
_ReadPartitioning: TypeAlias = Partitioning | PartitioningFactory | Literal["hive"] | list[str]

@overload
def partitioning(
    schema: Schema,
    *,
    flavor: None = None,
    dictionaries: dict[str, Array] | None = None,
) -> DirectoryPartitioning: ...
@overload
def partitioning(
    schema: Schema,
    *,
    flavor: Literal["filename", "hive"] | None = None,
    dictionaries: Literal["infer"],
) -> PartitioningFactory: ...
@overload
def partitioning(
    schema: Schema,
    *,
    flavor: Literal["filename"],
    dictionaries: dict[str, Array] | None = None,
) -> FilenamePartitioning: ...
@overload
def partitioning(
    *,
    field_names: list[str],
    flavor: Literal["filename"] | None = None,
) -> PartitioningFactory: ...
@overload
def partitioning(
    *,
    flavor: Literal["hive"],
) -> PartitioningFactory: ...
@overload
def partitioning(
    schema: Schema,
    *,
    flavor: Literal["hive"],
    dictionaries: dict[str, Array] | None = None,
) -> HivePartitioning: ...
def parquet_dataset(
    metadata_path: StrPath,
    schema: Schema | None = None,
    filesystem: SupportedFileSystem | str | None = None,
    format: ParquetFileFormat | None = None,
    partitioning: _ReadPartitioning | None = None,
    partition_base_dir: str | None = None,
) -> FileSystemDataset: ...
@overload
def dataset(
    source: StrPath | Sequence[StrPath] | Sequence[FileInfo],
    schema: Schema | None = None,
    format: FileFormat | _DatasetFormat | None = None,
    filesystem: SupportedFileSystem | str | None = None,
    partitioning: _ReadPartitioning | None = None,
    partition_base_dir: str | None = None,
    exclude_invalid_files: bool | None = None,
    ignore_prefixes: list[str] | None = None,
) -> FileSystemDataset: ...
@overload
def dataset(
    source: Sequence[Dataset],
    schema: Schema | None = None,
) -> UnionDataset: ...
@overload
def dataset(
    source: RecordBatch | Table | RecordBatchReader | Sequence[RecordBatch | Table],
    schema: Schema | None = None,
) -> InMemoryDataset: ...
def write_dataset(
    data: Dataset
    | Scanner
    | Table
    | RecordBatch
    | RecordBatchReader
    | Sequence[Table | RecordBatch]
    | Iterable[RecordBatch],
    base_dir: StrPath,
    *,
    basename_template: str | None = None,
    format: FileFormat | _DatasetFormat | None = None,
    partitioning: Partitioning | list[str] | tuple[str, ...] | None = None,
    partitioning_flavor: Literal["hive", "filename"] | None = None,
    schema: Schema | None = None,
    filesystem: SupportedFileSystem | str | None = None,
    file_options: FileWriteOptions | None = None,
    use_threads: bool = True,
    preserve_order: bool = False,
    max_partitions: int = 1024,
    max_open_files: int = 1024,
    max_rows_per_file: int = 0,
    min_rows_per_group: int = 0,
    max_rows_per_group: int = 1024 * 1024,
    file_visitor: Callable[[WrittenFile], None] | None = None,
    existing_data_behavior: Literal["error", "overwrite_or_ignore", "delete_matching"] = "error",
    create_dir: bool = True,
) -> None: ...
