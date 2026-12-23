import datetime as dt

from decimal import Decimal
from typing import Any, Literal

import pyarrow as pa

from pyarrow import lib
from typing_extensions import assert_type


def test_array_int():
    assert_type(pa.array([1, 2]), pa.Int64Array)
    assert_type(pa.array([pa.scalar(1), pa.scalar(2)]), pa.Array[pa.Int64Scalar])
    assert_type(pa.array([1.0, 2.0]), pa.DoubleArray)
    assert_type(pa.array([Decimal("2.0")]), pa.Decimal128Array)


def test_array_nullable():
    assert_type(pa.array([None, None]), pa.NullArray)
    assert_type(pa.array([1, None]), pa.Int64Array)
    assert_type(pa.array(["a", None]), pa.StringArray)
    assert_type(pa.array([b"a", None]), pa.BinaryArray)
    assert_type(pa.array([{"name": "a"}, None]), pa.StructArray)
    assert_type(pa.array([[1], [2, 3], None]), pa.ListArray[Any])
    masked = pa.array(
        obj=[1, 2],
        mask=[False, True],
        size=2,
        safe=True,
        from_pandas=False,
        memory_pool=pa.default_memory_pool(),
    )
    assert_type(masked, pa.Int64Array)
    assert_type(pa.infer_type([1, None]), pa.DataType)
    assert_type(pa.infer_type([1, None], mask=[False, True], from_pandas=True), pa.DataType)
    pa.infer_type([1], mask=["yes"])  # E: invalid-argument-type
    pa.array([1], size="one")  # E: no-matching-overload
    pa.array([1], mask=["no"])  # E: no-matching-overload
    pa.array(1, pa.int64())  # E: no-matching-overload
    pa.array([1], type="int128")  # E: no-matching-overload


def test_array_explicit_type():
    assert_type(pa.array([1], type=pa.int32()), pa.Int32Array)
    assert_type(pa.array(iter([1, 2]), pa.int16()), pa.Int16Array)
    assert_type(pa.array([None], pa.null()), pa.NullArray)
    assert_type(pa.array([True], pa.bool_()), pa.BooleanArray)
    assert_type(pa.array([1], pa.int8()), pa.Int8Array)
    assert_type(pa.array([1], pa.int64()), pa.Int64Array)
    assert_type(pa.array([1], pa.uint8()), pa.UInt8Array)
    assert_type(pa.array([1], pa.uint16()), pa.UInt16Array)
    assert_type(pa.array([1], pa.uint32()), pa.UInt32Array)
    assert_type(pa.array([1], pa.uint64()), pa.UInt64Array)
    assert_type(pa.array([1.0], pa.float16()), pa.HalfFloatArray)
    assert_type(pa.array([1.0], pa.float32()), pa.FloatArray)
    assert_type(pa.array([1.0], pa.float64()), pa.DoubleArray)
    assert_type(pa.array(["hi"], pa.string()), pa.StringArray)
    assert_type(pa.array(["hi"], pa.string_view()), pa.StringViewArray)
    assert_type(pa.array(["hi"], pa.large_string()), pa.LargeStringArray)
    assert_type(pa.array([b"hi"], pa.binary()), pa.BinaryArray)
    assert_type(pa.array([b"hi"], pa.binary_view()), pa.BinaryViewArray)
    assert_type(pa.array([b"hi"], pa.large_binary()), pa.LargeBinaryArray)
    assert_type(
        pa.array([[1]], pa.list_(pa.int8())), pa.Array[pa.Scalar[pa.ListType[lib.Int8Type]]]
    )
    assert_type(pa.array([b"hi"], pa.binary(2))[0].type, pa.FixedSizeBinaryType)
    assert_type(
        pa.array([Decimal("1.20")], pa.decimal128(10, 2))[0].type, pa.Decimal128Type[int, int]
    )
    values = [b"\x00" * 16]
    assert_type(pa.array(values, pa.uuid()), pa.Array[pa.UuidScalar])
    assert_type(pa.array(values, type=pa.uuid(), safe=True)[0], pa.UuidScalar)
    assert_type(pa.array([1], pa.infer_type([1])), pa.Array[pa.Scalar[pa.DataType]])


def test_array_bool():
    flags = pa.array([True, False])
    assert_type(flags, pa.BooleanArray)
    assert_type(flags.true_count, int)
    assert_type(flags.false_count, int)
    assert_type(pa.array([True, None])[0], pa.BooleanScalar)


def test_inferred_temporal_units():
    day = dt.date(2024, 5, 1)
    instant = dt.datetime(2024, 5, 1)
    clock = dt.time(6, 30)
    delta = dt.timedelta(seconds=2)
    period = pa.MonthDayNano((1, 0, 2))
    assert_type(pa.array([day]), pa.Date32Array)
    assert_type(pa.array([instant]), pa.TimestampArray[Literal["us"]])
    assert_type(pa.array([clock]), pa.Time64Array[Literal["us"]])
    assert_type(pa.array([delta]), pa.DurationArray[Literal["us"]])
    assert_type(pa.array([period]), pa.MonthDayNanoIntervalArray)
    assert_type(lib.asarray([day]), pa.Date32Array)
    assert_type(lib.asarray([instant]), pa.TimestampArray[Literal["us"]])
    assert_type(lib.asarray([clock]), pa.Time64Array[Literal["us"]])
    assert_type(lib.asarray([delta]), pa.DurationArray[Literal["us"]])
    assert_type(lib.asarray([period]), pa.MonthDayNanoIntervalArray)
    assert_type(pa.repeat(day, 3), pa.Date32Array)
    assert_type(pa.repeat(instant, 3), pa.TimestampArray[Literal["us"]])
    assert_type(pa.repeat(clock, 3), pa.Time64Array[Literal["us"]])
    assert_type(pa.repeat(delta, 3), pa.DurationArray[Literal["us"]])
    assert_type(pa.repeat(period, 3), pa.MonthDayNanoIntervalArray)


def test_asarray_preserves_arrays_and_infers_collections():
    assert_type(lib.asarray(pa.array([1], pa.int16())), pa.Int16Array)
    assert_type(lib.asarray([None]), pa.NullArray)
    assert_type(lib.asarray([True, None]), pa.BooleanArray)
    assert_type(lib.asarray([1, None]), pa.Int64Array)
    assert_type(lib.asarray([1.5]), pa.DoubleArray)
    assert_type(lib.asarray([Decimal("3.00")]), pa.Decimal128Array)
    assert_type(lib.asarray(["x", None]), pa.StringArray)
    assert_type(lib.asarray([b"x"]), pa.BinaryArray)
    assert_type(lib.asarray([{"x": 1}]), pa.StructArray)
    assert_type(lib.asarray([[1, 2]]), pa.ListArray[Any])
    assert_type(lib.asarray([1], pa.infer_type([1])), pa.Array[pa.Scalar[pa.DataType]])
    lib.asarray([1], type="integer")  # E: no-matching-overload
    lib.asarray([1], mask=[True])  # E: no-matching-overload


def test_array_primitive_aliases():
    assert_type(pa.array([None], "null"), pa.NullArray)
    assert_type(pa.array([False], "boolean"), pa.BooleanArray)
    assert_type(pa.array([1], "i1"), pa.Int8Array)
    assert_type(pa.array([1], "i2"), pa.Int16Array)
    assert_type(pa.array([1], "i4"), pa.Int32Array)
    assert_type(pa.array([1], "i8"), pa.Int64Array)
    assert_type(pa.array([1], "u1"), pa.UInt8Array)
    assert_type(pa.array([1], "u2"), pa.UInt16Array)
    assert_type(pa.array([1], "u4"), pa.UInt32Array)
    assert_type(pa.array([1], "u8"), pa.UInt64Array)
    assert_type(pa.array([1.5], "f2"), pa.HalfFloatArray)
    assert_type(pa.array([1.5], "f4"), pa.FloatArray)
    assert_type(pa.array([1.5], "f8"), pa.DoubleArray)
    assert_type(pa.array(["abc"], "utf8"), pa.StringArray)
    assert_type(pa.array(["abc"], "large_utf8"), pa.LargeStringArray)
    assert_type(pa.array(["abc"], "string_view"), pa.StringViewArray)
    assert_type(pa.array([b"abc"], "binary"), pa.BinaryArray)
    assert_type(pa.array([b"abc"], "large_binary"), pa.LargeBinaryArray)
    assert_type(pa.array([b"abc"], "binary_view"), pa.BinaryViewArray)


def test_asarray_primitive_aliases():
    assert_type(lib.asarray([None], "null"), pa.NullArray)
    assert_type(lib.asarray([False], "bool"), pa.BooleanArray)
    assert_type(lib.asarray([1], "int8"), pa.Int8Array)
    assert_type(lib.asarray([1], "int16"), pa.Int16Array)
    assert_type(lib.asarray([1], "int32"), pa.Int32Array)
    assert_type(lib.asarray([1], "int64"), pa.Int64Array)
    assert_type(lib.asarray([1], "uint8"), pa.UInt8Array)
    assert_type(lib.asarray([1], "uint16"), pa.UInt16Array)
    assert_type(lib.asarray([1], "uint32"), pa.UInt32Array)
    assert_type(lib.asarray([1], "uint64"), pa.UInt64Array)
    assert_type(lib.asarray([1.0], "halffloat"), pa.HalfFloatArray)
    assert_type(lib.asarray([1.0], "float"), pa.FloatArray)
    assert_type(lib.asarray([1.0], "double"), pa.DoubleArray)
    assert_type(lib.asarray(["abc"], "string"), pa.StringArray)
    assert_type(lib.asarray(["abc"], "large_string"), pa.LargeStringArray)
    assert_type(lib.asarray(["abc"], "string_view"), pa.StringViewArray)
    assert_type(lib.asarray([b"abc"], "binary"), pa.BinaryArray)
    assert_type(lib.asarray([b"abc"], "large_binary"), pa.LargeBinaryArray)
    assert_type(lib.asarray([b"abc"], "binary_view"), pa.BinaryViewArray)


def test_array_temporal_aliases():
    assert_type(pa.array([0], "date32[day]"), pa.Date32Array)
    assert_type(pa.array([0], "date64[ms]"), pa.Date64Array)
    assert_type(pa.array([0], "time32[s]"), pa.Time32Array[Literal["s"]])
    assert_type(pa.array([0], "time32[ms]"), pa.Time32Array[Literal["ms"]])
    assert_type(pa.array([0], "time64[us]"), pa.Time64Array[Literal["us"]])
    assert_type(pa.array([0], "time64[ns]"), pa.Time64Array[Literal["ns"]])
    assert_type(pa.array([0], "timestamp[s]"), pa.TimestampArray[Literal["s"]])
    assert_type(pa.array([0], "timestamp[ms]"), pa.TimestampArray[Literal["ms"]])
    assert_type(pa.array([0], "timestamp[us]"), pa.TimestampArray[Literal["us"]])
    assert_type(pa.array([0], "timestamp[ns]"), pa.TimestampArray[Literal["ns"]])
    assert_type(pa.array([0], "duration[s]"), pa.DurationArray[Literal["s"]])
    assert_type(pa.array([0], "duration[ms]"), pa.DurationArray[Literal["ms"]])
    assert_type(pa.array([0], "duration[us]"), pa.DurationArray[Literal["us"]])
    assert_type(pa.array([0], "duration[ns]"), pa.DurationArray[Literal["ns"]])
    assert_type(pa.array([(1, 2, 3)], "month_day_nano_interval"), pa.MonthDayNanoIntervalArray)
    assert_type(pa.array([0], pa.timestamp("ns", "UTC")), pa.TimestampArray[Literal["ns"], str])
    pa.array([0], "time32[us]")  # E: no-matching-overload


def test_asarray_temporal_types():
    assert_type(lib.asarray([0], "date32"), pa.Date32Array)
    assert_type(lib.asarray([0], "date64"), pa.Date64Array)
    assert_type(lib.asarray([0], pa.time32("s")), pa.Time32Array[Literal["s"]])
    assert_type(lib.asarray([0], pa.time32("ms")), pa.Time32Array[Literal["ms"]])
    assert_type(lib.asarray([0], pa.time64("us")), pa.Time64Array[Literal["us"]])
    assert_type(lib.asarray([0], pa.time64("ns")), pa.Time64Array[Literal["ns"]])
    assert_type(lib.asarray([0], pa.timestamp("s")), pa.TimestampArray[Literal["s"]])
    assert_type(lib.asarray([0], pa.timestamp("ms")), pa.TimestampArray[Literal["ms"]])
    assert_type(lib.asarray([0], pa.timestamp("us")), pa.TimestampArray[Literal["us"]])
    assert_type(lib.asarray([0], pa.timestamp("ns")), pa.TimestampArray[Literal["ns"]])
    assert_type(lib.asarray([0], pa.timestamp("s", "UTC")), pa.TimestampArray[Literal["s"], str])
    assert_type(lib.asarray([0], pa.duration("s")), pa.DurationArray[Literal["s"]])
    assert_type(lib.asarray([0], pa.duration("ms")), pa.DurationArray[Literal["ms"]])
    assert_type(lib.asarray([0], pa.duration("us")), pa.DurationArray[Literal["us"]])
    assert_type(lib.asarray([0], pa.duration("ns")), pa.DurationArray[Literal["ns"]])
    assert_type(
        lib.asarray([(1, 2, 3)], pa.month_day_nano_interval()), pa.MonthDayNanoIntervalArray
    )


def test_bare_array_defaults_to_scalar():
    def identity(a: pa.Array) -> pa.Array:
        return a

    out = identity(pa.array([pa.scalar(1)]))
    assert_type(out, pa.Array[pa.Scalar[pa.DataType]])
    assert_type(out[0], pa.Scalar[pa.DataType])
