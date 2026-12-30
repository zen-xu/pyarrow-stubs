import datetime as dt

from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal, Protocol

import pyarrow as pa

from typing_extensions import CapsuleType, assert_type


if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.lib as lib


def test_chunked_array():
    arr = pa.chunked_array([[1, None], [3]])
    assert_type(arr, pa.ChunkedArray[pa.Int64Scalar])
    assert_type(arr.type, lib.Int64Type)
    assert_type(arr.data, pa.ChunkedArray[pa.Int64Scalar])
    assert_type(arr[0], pa.Int64Scalar)
    assert_type(arr[1:], pa.ChunkedArray[pa.Int64Scalar])
    assert_type(arr.slice(offset=1, length=2), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(arr.chunk(0), pa.Array[pa.Int64Scalar])
    assert_type(arr.chunks, list[pa.Array[pa.Int64Scalar]])
    assert_type(arr.combine_chunks(pa.default_memory_pool()), pa.Array[pa.Int64Scalar])
    assert_type(arr.num_chunks, int)
    assert_type(arr.length(), int)
    assert_type(len(arr), int)
    assert_type(arr.null_count, int)
    assert_type(arr.nbytes, int)
    assert_type(arr.__sizeof__(), int)
    assert_type(arr.get_total_buffer_size(), int)
    assert_type(arr.is_cpu, bool)
    assert_type(arr.validate(full=True), None)
    assert_type(arr.to_string(indent=2, window=1, container_window=1, element_size_limit=50), str)
    assert_type(arr.format(skip_new_lines=True), str)
    arr["row"]  # E: invalid-argument-type
    arr.chunk("first")  # E: invalid-argument-type
    arr.getitem(1)  # E: missing-attribute


def test_chunked_array_string():
    arr = pa.chunked_array([["a"], ["b", None]])
    assert_type(arr, pa.ChunkedArray[pa.StringScalar])
    assert_type(next(iter(arr)), pa.StringScalar)
    assert_type(arr.to_pylist(), list[str | None])
    assert_type(arr.equals(pa.chunked_array([[1]])), bool)
    assert_type(arr.unique(), pa.Array[pa.StringScalar])
    assert_type(arr.value_counts(), pa.StructArray)
    assert_type(
        arr.index("b", start=1, end=3, memory_pool=pa.default_memory_pool()), pa.Int64Scalar
    )
    assert_type(arr.index(pa.scalar("a")), pa.Int64Scalar)
    arr.equals(pa.array(["a"]))  # E: invalid-argument-type
    arr.to_pylist(maps_as_pydicts="ignore")  # E: no-matching-overload


def test_chunked_array_from_arrays_and_python_values():
    first = pa.array([1], type=pa.int32())
    second = pa.array([2, None], type=pa.int32())
    parts = pa.chunked_array(arrays=[first, second])
    assert_type(parts, pa.ChunkedArray[pa.Int32Scalar])
    assert_type(pa.chunked_array(first)[0], pa.Int32Scalar)
    assert_type(pa.chunked_array(parts)[0], pa.Int32Scalar)
    assert_type(pa.chunked_array(parts, type=pa.int64())[0], pa.Int64Scalar)
    assert_type(pa.chunked_array([[None]])[0], pa.NullScalar)
    assert_type(pa.chunked_array([[True], [False, None]])[0], pa.BooleanScalar)
    assert_type(pa.chunked_array([[1.25, None]])[0], pa.DoubleScalar)
    assert_type(pa.chunked_array([[Decimal("2.50")]])[0], pa.Decimal128Scalar)
    assert_type(pa.chunked_array([[b"abc"]])[0], pa.BinaryScalar)
    assert_type(pa.chunked_array([[[1, 2], None]])[0], pa.ListScalar[Any])
    assert_type(pa.chunked_array([[{"id": 1}]])[0], pa.StructScalar)
    pa.chunked_array([1, 2])  # E: no-matching-overload
    pa.chunked_array([[1]], type="integerish")  # E: no-matching-overload


def test_chunked_array_temporal_inference():
    assert_type(pa.chunked_array([[dt.date.today()]])[0], pa.Date32Scalar)
    assert_type(pa.chunked_array([[dt.datetime(2020, 1, 1)]])[0], pa.TimestampScalar)
    assert_type(pa.chunked_array([[dt.time(8)]])[0], pa.Time64Scalar[Literal["us"]])
    delta = pa.chunked_array([[dt.timedelta(seconds=1)]])
    assert_type(delta[0], pa.DurationScalar[Literal["us"]])
    interval = pa.chunked_array([[pa.MonthDayNano((1, 0, 0))]])
    assert_type(interval[0], pa.MonthDayNanoIntervalScalar)


def test_chunked_array_numeric_chunks():
    assert_type(next(pa.chunked_array([[None]], type="null").iterchunks()), pa.NullArray)
    assert_type(next(pa.chunked_array([[True]], type="bool").iterchunks()), pa.BooleanArray)
    assert_type(next(pa.chunked_array([[1]], type="i1").iterchunks()), pa.Int8Array)
    assert_type(next(pa.chunked_array([[1]], type=pa.int16()).iterchunks()), pa.Int16Array)
    assert_type(next(pa.chunked_array([[1]], type="int32").iterchunks()), pa.Int32Array)
    assert_type(next(pa.chunked_array([[1]], type=pa.int64()).iterchunks()), pa.Int64Array)
    assert_type(next(pa.chunked_array([[1]], type=pa.uint8()).iterchunks()), pa.UInt8Array)
    assert_type(next(pa.chunked_array([[1]], type="u2").iterchunks()), pa.UInt16Array)
    assert_type(next(pa.chunked_array([[1]], type=pa.uint32()).iterchunks()), pa.UInt32Array)
    assert_type(next(pa.chunked_array([[1]], type="uint64").iterchunks()), pa.UInt64Array)
    half = pa.chunked_array([[np.float16(1)]], type=pa.float16())
    assert_type(next(half.iterchunks()), pa.HalfFloatArray)
    assert_type(next(pa.chunked_array([[1.0]], type="f4").iterchunks()), pa.FloatArray)
    assert_type(next(pa.chunked_array([[1.0]], type="double").iterchunks()), pa.DoubleArray)


def test_chunked_array_decimal_chunks():
    amounts = [[Decimal("1.20"), None]]
    small = pa.chunked_array(amounts, type=pa.decimal32(6, 2))
    medium = pa.chunked_array(amounts, type=pa.decimal64(15, 2))
    large = pa.chunked_array(amounts, type=pa.decimal128(30, 2))
    huge = pa.chunked_array(amounts, type=pa.decimal256(50, 2))
    assert_type(next(small.iterchunks()), pa.Decimal32Array)
    assert_type(next(medium.iterchunks()), pa.Decimal64Array)
    assert_type(next(large.iterchunks()), pa.Decimal128Array)
    assert_type(next(huge.iterchunks()), pa.Decimal256Array)
    assert_type(large.to_pylist(), list[Decimal | None])


def test_chunked_array_binary_and_text_chunks():
    raw = [[b"ab", b"cd"]]
    text = [["ab", "cd"]]
    assert_type(next(pa.chunked_array(raw, "binary").iterchunks()), pa.BinaryArray)
    assert_type(next(pa.chunked_array(raw, "large_binary").iterchunks()), pa.LargeBinaryArray)
    assert_type(next(pa.chunked_array(raw, pa.binary(2)).iterchunks()), pa.FixedSizeBinaryArray)
    assert_type(next(pa.chunked_array(raw, pa.binary_view()).iterchunks()), pa.BinaryViewArray)
    assert_type(next(pa.chunked_array(text, "utf8").iterchunks()), pa.StringArray)
    assert_type(next(pa.chunked_array(text, "large_utf8").iterchunks()), pa.LargeStringArray)
    assert_type(next(pa.chunked_array(text, pa.string_view()).iterchunks()), pa.StringViewArray)


def test_chunked_array_temporal_chunks():
    dates = [[dt.date.today()]]
    assert_type(next(pa.chunked_array(dates, "date32").iterchunks()), pa.Date32Array)
    assert_type(next(pa.chunked_array(dates, pa.date64()).iterchunks()), pa.Date64Array)
    times = [[dt.time(7, 30)]]
    assert_type(pa.chunked_array(times, "time32[s]")[0], pa.Time32Scalar[Literal["s"]])
    millis = pa.chunked_array(times, pa.time32("ms"))
    assert_type(next(millis.iterchunks()), pa.Time32Array[Literal["ms"]])
    assert_type(pa.chunked_array(times, "time64[us]")[0], pa.Time64Scalar[Literal["us"]])
    nanos = pa.chunked_array(times, pa.time64("ns"))
    assert_type(next(nanos.iterchunks()), pa.Time64Array[Literal["ns"]])
    assert_type(pa.chunked_array([[1]], "timestamp[s]")[0], pa.TimestampScalar[Literal["s"]])
    assert_type(pa.chunked_array([[1]], "timestamp[ms]")[0], pa.TimestampScalar[Literal["ms"]])
    assert_type(pa.chunked_array([[1]], "timestamp[us]")[0], pa.TimestampScalar[Literal["us"]])
    assert_type(pa.chunked_array([[1]], "timestamp[ns]")[0], pa.TimestampScalar[Literal["ns"]])
    zoned = pa.chunked_array([[1]], pa.timestamp("ms", tz="UTC"))
    assert_type(next(zoned.iterchunks()), pa.TimestampArray[Literal["ms"], str])
    assert_type(pa.chunked_array([[1]], "duration[s]")[0], pa.DurationScalar[Literal["s"]])
    assert_type(pa.chunked_array([[1]], "duration[ms]")[0], pa.DurationScalar[Literal["ms"]])
    assert_type(pa.chunked_array([[1]], "duration[us]")[0], pa.DurationScalar[Literal["us"]])
    duration = pa.chunked_array([[1]], pa.duration("ns"))
    assert_type(next(duration.iterchunks()), pa.DurationArray[Literal["ns"]])
    intervals = pa.chunked_array([[(1, 2, 3)]], pa.month_day_nano_interval())
    assert_type(next(intervals.iterchunks()), pa.MonthDayNanoIntervalArray)


def test_chunked_array_nested_chunks():
    rows = [[[1, 2], [3, 4]]]
    lists = pa.chunked_array(rows, pa.list_(pa.int32()))
    assert_type(next(lists.iterchunks()), pa.ListArray[pa.ListScalar[lib.Int32Type]])
    assert_type(lists.to_pylist(), list[list[int | None] | None])
    fixed = pa.chunked_array(rows, pa.list_(pa.int32(), 2))
    assert_type(next(fixed.iterchunks()), pa.FixedSizeListArray[lib.Int32Type, int])
    large = pa.chunked_array(rows, pa.large_list(pa.int32()))
    assert_type(next(large.iterchunks()), pa.LargeListArray[lib.Int32Type])
    views = pa.chunked_array(rows, pa.list_view(pa.int32()))
    assert_type(next(views.iterchunks()), pa.ListViewArray[lib.Int32Type])
    large_views = pa.chunked_array(rows, pa.large_list_view(pa.int32()))
    assert_type(next(large_views.iterchunks()), pa.LargeListViewArray[lib.Int32Type])
    pairs = pa.chunked_array([[[("a", 1)]]], pa.map_(pa.string(), pa.int32()))
    assert_type(next(pairs.iterchunks()), pa.MapArray[lib.StringType, lib.Int32Type])
    structs = pa.chunked_array([[{"id": 2}]], pa.struct([("id", pa.int32())]))
    assert_type(next(structs.iterchunks()), pa.StructArray)
    assert_type(structs.flatten(pa.default_memory_pool()), list[pa.ChunkedArray[Any]])
    assert_type(structs.to_pylist(maps_as_pydicts="strict"), list[dict[str, object] | None])
    union = pa.chunked_array([], pa.dense_union([pa.field("value", pa.int32())]))
    assert_type(next(union.iterchunks()), pa.UnionArray)


def test_chunked_array_encoded_and_extension_chunks():
    encoded = pa.chunked_array([["a", "a"]], pa.dictionary(pa.int8(), pa.string()))
    assert_type(next(encoded.iterchunks()), pa.DictionaryArray[lib.Int8Type, lib.StringType])
    assert_type(encoded.dictionary_encode()[0], pa.DictionaryScalar[lib.Int8Type, lib.StringType])
    runs = pa.chunked_array([], pa.run_end_encoded(pa.int16(), pa.string()))
    assert_type(next(runs.iterchunks()), pa.RunEndEncodedArray[lib.Int16Type, lib.StringType])
    assert_type(next(pa.chunked_array([], pa.bool8()).iterchunks()), pa.Bool8Array)
    assert_type(next(pa.chunked_array([], pa.uuid()).iterchunks()), pa.UuidArray)
    assert_type(next(pa.chunked_array([], pa.json_()).iterchunks()), pa.JsonArray)
    opaque = pa.chunked_array([], pa.opaque(pa.int32(), "sensor", "example"))
    assert_type(next(opaque.iterchunks()), pa.OpaqueArray)


def test_chunked_array_nulls_and_selection():
    arr = pa.chunked_array([[1.0, None], [float("nan")]])
    assert_type(arr.is_null(nan_is_null=True), pa.ChunkedArray[pa.BooleanScalar])
    assert_type(arr.is_nan(), pa.ChunkedArray[pa.BooleanScalar])
    assert_type(arr.is_valid(), pa.ChunkedArray[pa.BooleanScalar])
    assert_type(arr.fill_null(0.0), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(arr.fill_null(pa.scalar(1.0)), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(arr.drop_null(), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(arr.filter(arr.is_valid()), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(arr.filter([True, None, False], "emit_null"), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(arr.take(pa.array([2, 0])), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(
        arr.sort("descending", null_placement="at_start"), pa.ChunkedArray[pa.DoubleScalar]
    )
    arr.filter([1, 2])  # E: invalid-argument-type
    arr.filter([True], "keep")  # E: invalid-argument-type
    arr.take(["first"])  # E: invalid-argument-type
    arr.sort("reverse")  # E: invalid-argument-type


def test_chunked_array_conversions():
    arr = pa.chunked_array([[1, None], [2]])
    cast = arr.cast(pa.int32(), safe=True)
    assert_type(cast, pa.ChunkedArray[pa.Int32Scalar])
    assert_type(next(cast.iterchunks()), pa.Int32Array)
    assert_type(arr.cast(pa.timestamp("ns", "UTC"))[0], pa.TimestampScalar[Literal["ns"], str])
    options = pc.CastOptions.unsafe(pa.int16())
    assert_type(arr.cast(options=options), pa.ChunkedArray[pa.Scalar[pa.DataType]])
    assert_type(arr.cast(None, None, options), pa.ChunkedArray[pa.Scalar[pa.DataType]])
    assert_type(arr.to_numpy(zero_copy_only=False), np.ndarray)
    assert_type(arr.__array__(dtype=np.dtype("float64"), copy=True), np.ndarray)
    assert_type(arr.to_pandas(integer_object_nulls=True), pd.Series)
    assert_type(arr.__arrow_c_stream__(), CapsuleType)
    encoded = arr.dictionary_encode(null_encoding="encode")
    assert_type(encoded[0], pa.DictionaryScalar[lib.Int32Type, lib.Int64Type])
    assert_type(encoded.to_pylist(), list[int | None])
    unified = encoded.unify_dictionaries(memory_pool=pa.default_memory_pool())
    assert_type(next(unified.iterchunks()), pa.DictionaryArray[lib.Int32Type, lib.Int64Type])
    arr.cast()  # E: no-matching-overload
    arr.cast(pa.int32(), options=options)  # E: no-matching-overload
    arr.cast(safe=False, options=options)  # E: invalid-argument-type
    arr.cast(pa.int32(), memory_pool=pa.default_memory_pool())  # E: no-matching-overload
    arr.dictionary_encode("drop")  # E: no-matching-overload


def test_bare_chunked_array_defaults_to_scalar():
    def identity(a: pa.ChunkedArray) -> pa.ChunkedArray:
        return a

    out = identity(pa.chunked_array([[1, 2]]))
    assert_type(out, pa.ChunkedArray[pa.Scalar[pa.DataType]])
    assert_type(out[0], pa.Scalar[pa.DataType])


def test_chunked_array_arrow_c_stream_protocol():
    class ArrowStreamExportable(Protocol):
        def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

    def consume(data: ArrowStreamExportable) -> None: ...

    consume(pa.chunked_array([[1, 2]]))
