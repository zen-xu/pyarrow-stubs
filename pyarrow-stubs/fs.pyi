from _typeshed import StrPath
from fsspec import AbstractFileSystem
from pyarrow._azurefs import AzureFileSystem
from pyarrow._fs import (  # noqa
    FileInfo,
    FileSelector,
    FileSystem,
    FileSystemHandler,
    FileType,
    LocalFileSystem,
    PyFileSystem,
    SubTreeFileSystem,
    SupportedFileSystem,
    _MockFileSystem,
)
from pyarrow._gcsfs import GcsFileSystem
from pyarrow._hdfs import HadoopFileSystem
from pyarrow._s3fs import (  # noqa
    AwsDefaultS3RetryStrategy,
    AwsStandardS3RetryStrategy,
    S3FileSystem,
    S3LogLevel,
    S3RetryStrategy,
    ensure_s3_finalized,
    ensure_s3_initialized,
    finalize_s3,
    initialize_s3,
    resolve_s3_region,
)
from pyarrow.lib import KeyValueMetadata, PythonFile

FileStats = FileInfo

def copy_files(
    source: StrPath,
    destination: StrPath,
    source_filesystem: SupportedFileSystem | None = None,
    destination_filesystem: SupportedFileSystem | None = None,
    *,
    chunk_size: int = 1024 * 1024,
    use_threads: bool = True,
) -> None: ...

class FSSpecHandler(FileSystemHandler):
    fs: AbstractFileSystem
    def __init__(self, fs: AbstractFileSystem) -> None: ...
    def get_type_name(self) -> str: ...
    def normalize_path(self, path: str) -> str: ...
    def get_file_info(self, paths: list[str]) -> list[FileInfo]: ...
    def get_file_info_selector(self, selector: FileSelector) -> list[FileInfo]: ...
    def create_dir(self, path: str, recursive: bool) -> None: ...
    def delete_dir(self, path: str) -> None: ...
    def delete_dir_contents(self, path: str, missing_dir_ok: bool) -> None: ...  # ty: ignore[incompatible-method-override]
    def delete_root_dir_contents(self) -> None: ...
    def delete_file(self, path: str) -> None: ...
    def move(self, src: str, dest: str) -> None: ...
    def copy_file(self, src: str, dest: str) -> None: ...
    def open_input_stream(self, path: str) -> PythonFile: ...
    def open_input_file(self, path: str) -> PythonFile: ...
    def open_output_stream(self, path: str, metadata: KeyValueMetadata | None) -> PythonFile: ...
    def open_append_stream(self, path: str, metadata: KeyValueMetadata | None) -> PythonFile: ...

__all__ = [
    # _fs
    "FileSelector",
    "FileType",
    "FileInfo",
    "FileSystem",
    "LocalFileSystem",
    "SubTreeFileSystem",
    "_MockFileSystem",
    "FileSystemHandler",
    "PyFileSystem",
    # _azurefs
    "AzureFileSystem",
    # _hdfs
    "HadoopFileSystem",
    # _gcsfs
    "GcsFileSystem",
    # _s3fs
    "AwsDefaultS3RetryStrategy",
    "AwsStandardS3RetryStrategy",
    "S3FileSystem",
    "S3LogLevel",
    "S3RetryStrategy",
    "ensure_s3_initialized",
    "finalize_s3",
    "ensure_s3_finalized",
    "initialize_s3",
    "resolve_s3_region",
    # fs
    "FileStats",
    "copy_files",
    "FSSpecHandler",
]
