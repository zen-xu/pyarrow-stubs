from collections.abc import Iterator
from datetime import timedelta

import cffi
import pyarrow as pa
import pyarrow.parquet.encryption as pe

from pyarrow.cffi import ffi
from typing_extensions import assert_type


def test_runtime_and_build_info():
    build = assert_type(pa.build_info, pa.BuildInfo)
    assert isinstance(build, pa.BuildInfo)
    cpp = assert_type(build.cpp_build_info, pa.CppBuildInfo)
    assert isinstance(cpp, pa.CppBuildInfo)
    assert cpp == pa.cpp_build_info
    version = assert_type(cpp.version_info, pa.VersionInfo)
    assert isinstance(version, pa.VersionInfo)
    assert version == pa.cpp_version_info
    assert cpp.version == pa.cpp_version
    assert cpp.version.startswith(f"{version.major}.{version.minor}.{version.patch}")
    info = assert_type(pa.runtime_info(), pa.RuntimeInfo)
    assert isinstance(info, pa.RuntimeInfo)
    assert isinstance(info.simd_level, str)
    assert isinstance(info.detected_simd_level, str)


def test_metadata_iterators_preserve_duplicate_keys():
    metadata = pa.KeyValueMetadata([("a", "first"), (b"a", b"second"), ("b", b"last")])
    keys = assert_type(metadata.keys(), Iterator[bytes])
    values = assert_type(metadata.values(), Iterator[bytes])
    items = assert_type(metadata.items(), Iterator[tuple[bytes, bytes]])
    assert next(keys) == b"a"
    assert list(keys) == [b"a", b"b"]
    assert next(values) == b"first"
    assert list(values) == [b"second", b"last"]
    assert next(items) == (b"a", b"first")
    assert list(items) == [(b"a", b"second"), (b"b", b"last")]
    assert metadata.get_all("a") == [b"first", b"second"]
    assert metadata.to_dict() == {b"a": b"first", b"b": b"last"}


def test_c_schema_transfer_preserves_metadata():
    assert isinstance(assert_type(ffi, cffi.FFI), cffi.FFI)
    schema = pa.schema([pa.field("id", pa.int32(), nullable=False)], metadata={b"key": b"value"})
    out = ffi.new("struct ArrowSchema *")
    address = int(ffi.cast("uintptr_t", out))
    exported = assert_type(schema._export_to_c(address), None)
    restored = assert_type(pa.Schema._import_from_c(address), pa.Schema)
    assert exported is None
    assert isinstance(restored, pa.Schema)
    assert restored.equals(schema, check_metadata=True)


def test_parquet_encryption_configuration():
    columns = {"key-a": ["id", "label"], "key-b": ["value"]}
    lifetime = timedelta(minutes=5)
    config = pe.EncryptionConfiguration("footer", column_keys=columns, cache_lifetime=lifetime)
    assert assert_type(config.footer_key, str) == "footer"
    assert assert_type(config.column_keys, dict[str, list[str]]) == columns
    assert assert_type(config.cache_lifetime, timedelta) == lifetime
    decryption = pe.DecryptionConfiguration(cache_lifetime=lifetime, read_kms_url=True)
    assert assert_type(decryption.read_kms_url, bool) is True
    assert assert_type(decryption.cache_lifetime, timedelta) == lifetime
