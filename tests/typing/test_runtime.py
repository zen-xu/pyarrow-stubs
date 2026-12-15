import datetime as dt

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.lib as lib
import pyarrow.util as util

from typing_extensions import assert_type


if TYPE_CHECKING:
    import cffi
    import pyarrow.benchmark as benchmark
    import pyarrow.cffi as arrow_cffi


def test_build_information():
    assert_type(pa.__version__, str)
    assert_type(pa.build_info, pa.BuildInfo)
    assert_type(pa.build_info.build_type, str)
    assert_type(pa.build_info.cpp_build_info, pa.CppBuildInfo)
    assert_type(pa.cpp_build_info, pa.CppBuildInfo)
    assert_type(pa.cpp_build_info.version_info, pa.VersionInfo)
    assert_type(pa.cpp_version_info.major, int)
    assert_type(pa.cpp_version_info.minor, int)
    assert_type(pa.cpp_version_info.patch, int)
    assert_type(pa.cpp_version, str)
    assert_type(pa.is_opentelemetry_enabled(), bool)
    assert_type(pa.runtime_info(), pa.RuntimeInfo)
    assert_type(pa.runtime_info().simd_level, str)
    assert_type(pa.runtime_info().detected_simd_level, str)
    assert_type(pa.show_versions(), None)
    assert_type(pa.show_info(), None)


def test_thread_controls():
    assert_type(pa.cpu_count(), int)
    assert_type(pa.io_thread_count(), int)
    assert_type(pa.set_cpu_count(2), None)
    assert_type(pa.set_io_thread_count(4), None)
    assert_type(lib.is_threading_enabled(), bool)
    pa.set_cpu_count("two")  # E: invalid-argument-type


def test_native_integration():
    assert_type(pa.get_include(), str)
    assert_type(pa.get_libraries(), list[str])
    assert_type(pa.get_library_dirs(), list[str])
    assert_type(pa.create_library_symlinks(), None)
    assert_type(arrow_cffi.ffi, cffi.FFI)
    assert_type(arrow_cffi.c_source, str)
    assert_type(benchmark.benchmark_PandasObjectIsNull([None, 1]), None)


def test_datetime_helpers():
    assert_type(pa.set_timezone_db_path("/tzdb"), None)
    assert_type(lib.string_to_tzinfo("UTC"), dt.tzinfo)
    assert_type(lib.string_to_tzinfo("UTC", prefer_zoneinfo=False), dt.tzinfo)
    assert_type(lib.tzinfo_to_string(dt.timezone.utc), str)
    assert_type(lib.Type_DECIMAL32, int)
    assert_type(lib.Type_DECIMAL64, int)
    assert_type(lib.Type_INTERVAL_MONTHS, int)
    assert_type(lib.Type_INTERVAL_DAY_TIME, int)
    period = pa.MonthDayNano((1, 2, 3))
    assert_type(period.months, int)
    assert_type(period.days, int)
    assert_type(period.nanoseconds, int)


def test_type_introspection():
    dtype = pa.from_numpy_dtype(np.dtype("int32"))
    assert_type(dtype, pa.DataType)
    assert_type(dtype.id, int)
    assert_type(dtype.bit_width, int)
    assert_type(dtype.byte_width, int)
    assert_type(dtype.num_buffers, int)
    assert_type(dtype.num_fields, int)
    assert_type(dtype.equals("int32", check_metadata=True), bool)
    assert_type(
        dtype.to_pandas_dtype(), type[np.generic] | np.dtype | pd.api.extensions.ExtensionDtype
    )
    assert_type(lib.is_boolean_value(True), bool)
    assert_type(lib.is_integer_value(2), bool)
    assert_type(lib.is_float_value(2.5), bool)


def test_exception_hierarchy():
    def accepts_exception(exc: pa.ArrowException) -> str:
        return str(exc)

    accepts_exception(pa.ArrowInvalid("invalid"))
    accepts_exception(pa.ArrowMemoryError("memory"))
    accepts_exception(pa.ArrowKeyError("key"))
    accepts_exception(pa.ArrowTypeError("type"))
    accepts_exception(pa.ArrowIndexError("index"))
    accepts_exception(pa.ArrowNotImplementedError("unsupported"))
    accepts_exception(pa.ArrowCapacityError("capacity"))
    accepts_exception(pa.ArrowSerializationError("serialization"))
    accepts_exception(pa.ArrowCancelled("cancelled", signum=2))
    assert_type(pa.ArrowCancelled("cancelled").signum, int | None)
    assert_type(pa.ArrowIOError("io"), OSError)
    accepts_exception(ValueError())  # E: invalid-argument-type


def test_signal_handling():
    assert_type(pa.enable_signal_handlers(False), None)
    assert_type(lib.have_signal_refcycle, bool)
    with lib.SignalStopHandler() as handler:
        assert_type(handler.stop_token, lib.StopToken)


def test_utilities():
    @util.doc("Format an integer")
    def format_number(number: int) -> str:
        return str(number)

    assert_type(format_number(1), str)
    format_number("1")  # E: invalid-argument-type
    assert_type(util.product([2, 3]), int)
    assert_type(util.product([1.5, 2.5]), float)
    assert_type(util.get_contiguous_span((2, 3), (12, 4), 4), tuple[int, int])
    assert_type(util.find_free_port(), int)
    assert_type(util.guid(), str)
    assert_type(util.download_tzdata_on_windows(), None)
    assert_type(lib.encode_file_path("path/to/file"), bytes)
    assert_type(lib.tobytes("abc"), bytes)
    lib.frombytes(b"abc", safe=True)
    lib.encode_file_path(123)  # E: invalid-argument-type
    lib.frombytes("abc")  # E: invalid-argument-type
