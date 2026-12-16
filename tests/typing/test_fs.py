from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.fs as fs

from typing_extensions import assert_type


if TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from fsspec.implementations.memory import MemoryFileSystem


def test_file_info():
    info = fs.FileInfo("dir/data.csv", fs.FileType.File, mtime=datetime.now(timezone.utc), size=42)
    assert_type(info.type, fs.FileType)
    assert_type(info.is_file, bool)
    assert_type(info.path, str)
    assert_type(info.base_name, str)
    assert_type(info.extension, str)
    assert_type(info.size, int | None)
    assert_type(info.mtime, datetime | None)
    assert_type(info.mtime_ns, int | None)
    assert_type(fs.FileStats("dir", fs.FileType.Directory, mtime_ns=42), fs.FileInfo)
    fs.FileInfo("unknown", fs.FileType.Unknown, mtime=10.5)
    fs.FileInfo("missing", fs.FileType.NotFound)
    fs.FileInfo("dir", "directory")  # E: invalid-argument-type
    fs.FileInfo("data", mtime_ns=1.2)  # E: invalid-argument-type
    info.path = "renamed"  # E: invalid-assignment


def test_discovery():
    selector = fs.FileSelector("warehouse", allow_not_found=True, recursive=True)
    assert_type(selector.base_dir, str)
    assert_type(selector.recursive, bool)
    assert_type(selector.allow_not_found, bool)
    local = fs.LocalFileSystem(use_mmap=True)
    assert_type(local.type_name, str)
    assert_type(local.normalize_path(selector.base_dir), str)
    assert_type(local.get_file_info("warehouse"), fs.FileInfo)
    assert_type(local.get_file_info(b"warehouse"), fs.FileInfo)
    assert_type(local.get_file_info(["a", "b"]), list[fs.FileInfo])
    assert_type(local.get_file_info(("a", "b")), list[fs.FileInfo])
    assert_type(local.get_file_info(selector), list[fs.FileInfo])
    local.get_file_info([123])  # E: no-matching-overload
    fs.LocalFileSystem(True)  # E: too-many-positional-arguments
    fs.FileSelector("dir", recursive="yes")  # E: invalid-argument-type


def test_uri_and_subtree():
    assert_type(fs.FileSystem.from_uri(Path("warehouse")), tuple[fs.FileSystem, str])
    storage, path = fs.FileSystem.from_uri("file:///tmp/warehouse")
    assert_type(storage, fs.FileSystem)
    assert_type(path, str)
    subtree = fs.SubTreeFileSystem(path, storage)
    assert_type(subtree.base_path, str)
    assert_type(subtree.base_fs, fs.FileSystem)
    assert_type(subtree.equals(storage), bool)
    assert_type(fs.LocalFileSystem.from_uri("s3://bucket/data"), tuple[fs.FileSystem, str])
    fs.SubTreeFileSystem(path, "file")  # E: invalid-argument-type
    storage.equals(path)  # E: invalid-argument-type


def test_file_operations():
    storage = fs.LocalFileSystem()
    assert_type(storage.create_dir("staging", recursive=False), None)
    assert_type(storage.copy_file("source", "staging/part"), None)
    assert_type(storage.move("staging/part", "target"), None)
    assert_type(storage.delete_file("target"), None)
    assert_type(storage.delete_dir_contents("staging", missing_dir_ok=True), None)
    assert_type(storage.delete_dir("staging"), None)
    assert_type(
        fs.copy_files(
            Path("source"),
            "backup",
            source_filesystem=storage,
            destination_filesystem=fs.SubTreeFileSystem("archive", storage),
            chunk_size=8192,
            use_threads=False,
        ),
        None,
    )
    storage.create_dir("staging", False)  # E: too-many-positional-arguments
    storage.delete_dir_contents("staging", True)  # E: too-many-positional-arguments
    fs.copy_files("src", "dest", chunk_size="8KB")  # E: invalid-argument-type


def test_streams():
    storage = fs.LocalFileSystem()
    assert_type(storage.open_input_file("data.arrow"), pa.NativeFile)
    assert_type(storage.open_input_stream("log.gz", compression="gzip"), pa.NativeFile)
    metadata = pa.KeyValueMetadata({"Content-Type": "text/plain"})
    assert_type(
        storage.open_output_stream("log", buffer_size=4096, metadata=metadata), pa.NativeFile
    )
    assert_type(
        storage.open_append_stream("log", compression=None, metadata={"source": "logs"}),
        pa.NativeFile,
    )
    storage.open_input_file("log", compression="gzip")  # E: unknown-argument
    storage.open_input_stream("log", buffer_size="auto")  # E: invalid-argument-type
    storage.open_output_stream("log", metadata=42)  # E: invalid-argument-type


def test_fsspec_adapter():
    backend = MemoryFileSystem()
    handler = fs.FSSpecHandler(backend)
    assert_type(handler.fs, AbstractFileSystem)
    handler.delete_dir_contents("dir")  # E: missing-argument
    assert_type(handler.get_type_name(), str)
    assert_type(handler.normalize_path("/data"), str)
    assert_type(handler.create_dir("dir", recursive=True), None)
    assert_type(handler.get_file_info(["dir"]), list[fs.FileInfo])
    assert_type(handler.get_file_info_selector(fs.FileSelector("dir")), list[fs.FileInfo])
    assert_type(handler.open_output_stream("dir/a", None), pa.PythonFile)
    assert_type(handler.open_append_stream("dir/a", None), pa.PythonFile)
    assert_type(handler.open_input_stream("dir/a"), pa.PythonFile)
    assert_type(handler.open_input_file("dir/a"), pa.PythonFile)
    assert_type(handler.copy_file("dir/a", "dir/b"), None)
    assert_type(handler.move("dir/b", "dir/c"), None)
    assert_type(handler.delete_file("dir/a"), None)
    assert_type(handler.delete_dir_contents("dir", missing_dir_ok=True), None)
    assert_type(handler.delete_dir("dir"), None)
    assert_type(handler.delete_root_dir_contents(), None)
    adapter = fs.PyFileSystem(handler)
    assert_type(adapter.handler, fs.FileSystemHandler)
    assert_type(adapter.get_file_info("dir"), fs.FileInfo)
    assert_type(fs.copy_files("input", "out", destination_filesystem=backend), None)
    fs.PyFileSystem(backend)  # E: invalid-argument-type
    fs.FSSpecHandler(fs.LocalFileSystem())  # E: invalid-argument-type


def test_handler_callbacks():
    handler = fs.PyFileSystem(fs.FSSpecHandler(MemoryFileSystem())).handler
    assert_type(handler.get_type_name(), str)
    assert_type(handler.normalize_path("data"), str)
    assert_type(handler.get_file_info(["data"]), list[fs.FileInfo])
    assert_type(handler.get_file_info_selector(fs.FileSelector("data")), list[fs.FileInfo])
    assert_type(handler.create_dir("data", True), None)
    assert_type(handler.open_output_stream("data/a", pa.KeyValueMetadata({})), pa.NativeFile)
    assert_type(handler.open_append_stream("data/a", None), pa.NativeFile)
    assert_type(handler.open_input_file("data/a"), pa.NativeFile)
    assert_type(handler.open_input_stream("data/a"), pa.NativeFile)
    assert_type(handler.move("data/a", "data/b"), None)
    assert_type(handler.copy_file("data/b", "data/c"), None)
    assert_type(handler.delete_file("data/b"), None)
    assert_type(handler.delete_dir_contents("data", missing_dir_ok=False), None)
    assert_type(handler.delete_dir("data"), None)
    assert_type(handler.delete_root_dir_contents(), None)
    handler.get_file_info("data")  # E: invalid-argument-type
    handler.get_file_info_selector("data")  # E: invalid-argument-type
    handler.open_output_stream("data/a")  # E: missing-argument
