from typing import Literal

import pyarrow as pa
import pyarrow.lib as lib

from typing_extensions import assert_type


def test_null_type():
    assert_type(pa.null(), lib.NullType)
    assert_type(pa.type_for_alias("null"), lib.NullType)
    assert_type(lib.ensure_type("null"), lib.NullType)


def test_bool_type():
    assert_type(pa.bool_(), lib.BoolType)
    assert_type(pa.type_for_alias("bool"), lib.BoolType)
    assert_type(lib.ensure_type("bool"), lib.BoolType)
    assert_type(pa.type_for_alias("boolean"), lib.BoolType)
    assert_type(lib.ensure_type("boolean"), lib.BoolType)


def test_int8_type():
    assert_type(pa.int8(), lib.Int8Type)
    assert_type(pa.type_for_alias("int8"), lib.Int8Type)
    assert_type(lib.ensure_type("int8"), lib.Int8Type)
    assert_type(pa.type_for_alias("i1"), lib.Int8Type)
    assert_type(lib.ensure_type("i1"), lib.Int8Type)


def test_int16_type():
    assert_type(pa.int16(), lib.Int16Type)
    assert_type(pa.type_for_alias("int16"), lib.Int16Type)
    assert_type(lib.ensure_type("int16"), lib.Int16Type)
    assert_type(pa.type_for_alias("i2"), lib.Int16Type)
    assert_type(lib.ensure_type("i2"), lib.Int16Type)


def test_int32_type():
    assert_type(pa.int32(), lib.Int32Type)
    assert_type(pa.type_for_alias("int32"), lib.Int32Type)
    assert_type(lib.ensure_type("int32"), lib.Int32Type)
    assert_type(pa.type_for_alias("i4"), lib.Int32Type)
    assert_type(lib.ensure_type("i4"), lib.Int32Type)


def test_int64_type():
    assert_type(pa.int64(), lib.Int64Type)
    assert_type(pa.type_for_alias("int64"), lib.Int64Type)
    assert_type(lib.ensure_type("int64"), lib.Int64Type)
    assert_type(pa.type_for_alias("i8"), lib.Int64Type)
    assert_type(lib.ensure_type("i8"), lib.Int64Type)


def test_uint8_type():
    assert_type(pa.uint8(), lib.UInt8Type)
    assert_type(pa.type_for_alias("uint8"), lib.UInt8Type)
    assert_type(lib.ensure_type("uint8"), lib.UInt8Type)
    assert_type(pa.type_for_alias("u1"), lib.UInt8Type)
    assert_type(lib.ensure_type("u1"), lib.UInt8Type)


def test_uint16_type():
    assert_type(pa.uint16(), lib.UInt16Type)
    assert_type(pa.type_for_alias("uint16"), lib.UInt16Type)
    assert_type(lib.ensure_type("uint16"), lib.UInt16Type)
    assert_type(pa.type_for_alias("u2"), lib.UInt16Type)
    assert_type(lib.ensure_type("u2"), lib.UInt16Type)


def test_uint32_type():
    assert_type(pa.uint32(), lib.Uint32Type)
    assert_type(pa.type_for_alias("uint32"), lib.Uint32Type)
    assert_type(lib.ensure_type("uint32"), lib.Uint32Type)
    assert_type(pa.type_for_alias("u4"), lib.Uint32Type)
    assert_type(lib.ensure_type("u4"), lib.Uint32Type)


def test_uint64_type():
    assert_type(pa.uint64(), lib.UInt64Type)
    assert_type(pa.type_for_alias("uint64"), lib.UInt64Type)
    assert_type(lib.ensure_type("uint64"), lib.UInt64Type)
    assert_type(pa.type_for_alias("u8"), lib.UInt64Type)
    assert_type(lib.ensure_type("u8"), lib.UInt64Type)


def test_float16_type():
    assert_type(pa.float16(), lib.Float16Type)
    assert_type(pa.type_for_alias("float16"), lib.Float16Type)
    assert_type(lib.ensure_type("float16"), lib.Float16Type)
    assert_type(pa.type_for_alias("halffloat"), lib.Float16Type)
    assert_type(lib.ensure_type("halffloat"), lib.Float16Type)
    assert_type(pa.type_for_alias("f2"), lib.Float16Type)
    assert_type(lib.ensure_type("f2"), lib.Float16Type)


def test_float32_type():
    assert_type(pa.float32(), lib.Float32Type)
    assert_type(pa.type_for_alias("float32"), lib.Float32Type)
    assert_type(lib.ensure_type("float32"), lib.Float32Type)
    assert_type(pa.type_for_alias("float"), lib.Float32Type)
    assert_type(lib.ensure_type("float"), lib.Float32Type)
    assert_type(pa.type_for_alias("f4"), lib.Float32Type)
    assert_type(lib.ensure_type("f4"), lib.Float32Type)


def test_float64_type():
    assert_type(pa.float64(), lib.Float64Type)
    assert_type(pa.type_for_alias("float64"), lib.Float64Type)
    assert_type(lib.ensure_type("float64"), lib.Float64Type)
    assert_type(pa.type_for_alias("double"), lib.Float64Type)
    assert_type(lib.ensure_type("double"), lib.Float64Type)
    assert_type(pa.type_for_alias("f8"), lib.Float64Type)
    assert_type(lib.ensure_type("f8"), lib.Float64Type)


def test_string_type():
    assert_type(pa.string(), lib.StringType)
    assert_type(pa.type_for_alias("string"), lib.StringType)
    assert_type(lib.ensure_type("string"), lib.StringType)
    assert_type(pa.type_for_alias("str"), lib.StringType)
    assert_type(lib.ensure_type("str"), lib.StringType)


def test_utf8_type():
    assert_type(pa.utf8(), lib.StringType)
    assert_type(pa.type_for_alias("utf8"), lib.StringType)
    assert_type(lib.ensure_type("utf8"), lib.StringType)


def test_binary_type():
    assert_type(pa.binary(), lib.BinaryType)
    assert_type(pa.type_for_alias("binary"), lib.BinaryType)
    assert_type(lib.ensure_type("binary"), lib.BinaryType)


def test_binary_view_type():
    assert_type(pa.binary_view(), lib.BinaryViewType)
    assert_type(pa.type_for_alias("binary_view"), lib.BinaryViewType)
    assert_type(lib.ensure_type("binary_view"), lib.BinaryViewType)


def test_string_view_type():
    assert_type(pa.string_view(), lib.StringViewType)
    assert_type(pa.type_for_alias("string_view"), lib.StringViewType)
    assert_type(lib.ensure_type("string_view"), lib.StringViewType)


def test_large_utf8_type():
    assert_type(pa.large_utf8(), lib.LargeStringType)
    assert_type(pa.type_for_alias("large_utf8"), lib.LargeStringType)
    assert_type(lib.ensure_type("large_utf8"), lib.LargeStringType)


def test_large_string_type():
    assert_type(pa.large_string(), lib.LargeStringType)
    assert_type(pa.type_for_alias("large_string"), lib.LargeStringType)
    assert_type(lib.ensure_type("large_string"), lib.LargeStringType)
    assert_type(pa.type_for_alias("large_str"), lib.LargeStringType)
    assert_type(lib.ensure_type("large_str"), lib.LargeStringType)


def test_large_binary_type():
    assert_type(pa.large_binary(), lib.LargeBinaryType)
    assert_type(pa.type_for_alias("large_binary"), lib.LargeBinaryType)
    assert_type(lib.ensure_type("large_binary"), lib.LargeBinaryType)


def test_date32_type():
    assert_type(pa.date32(), lib.Date32Type)
    assert_type(pa.type_for_alias("date32"), lib.Date32Type)
    assert_type(lib.ensure_type("date32"), lib.Date32Type)
    assert_type(pa.type_for_alias("date32[day]"), lib.Date32Type)
    assert_type(lib.ensure_type("date32[day]"), lib.Date32Type)


def test_date64_type():
    assert_type(pa.date64(), lib.Date64Type)
    assert_type(pa.type_for_alias("date64"), lib.Date64Type)
    assert_type(lib.ensure_type("date64"), lib.Date64Type)
    assert_type(pa.type_for_alias("date64[ms]"), lib.Date64Type)
    assert_type(lib.ensure_type("date64[ms]"), lib.Date64Type)


def test_month_day_nano_interval_type():
    assert_type(pa.month_day_nano_interval(), lib.MonthDayNanoIntervalType)
    assert_type(pa.type_for_alias("month_day_nano_interval"), lib.MonthDayNanoIntervalType)
    assert_type(lib.ensure_type("month_day_nano_interval"), lib.MonthDayNanoIntervalType)


def test_time32_units():
    assert_type(pa.time32("s"), pa.Time32Type[Literal["s"]])
    assert_type(pa.time32("s").unit, Literal["s"])
    assert_type(pa.type_for_alias("time32[s]"), pa.Time32Type[Literal["s"]])
    assert_type(lib.ensure_type("time32[s]"), pa.Time32Type[Literal["s"]])
    assert_type(pa.time32("ms"), pa.Time32Type[Literal["ms"]])
    assert_type(pa.time32("ms").unit, Literal["ms"])
    assert_type(pa.type_for_alias("time32[ms]"), pa.Time32Type[Literal["ms"]])
    assert_type(lib.ensure_type("time32[ms]"), pa.Time32Type[Literal["ms"]])


def test_time64_units():
    assert_type(pa.time64("us"), pa.Time64Type[Literal["us"]])
    assert_type(pa.time64("us").unit, Literal["us"])
    assert_type(pa.type_for_alias("time64[us]"), pa.Time64Type[Literal["us"]])
    assert_type(lib.ensure_type("time64[us]"), pa.Time64Type[Literal["us"]])
    assert_type(pa.time64("ns"), pa.Time64Type[Literal["ns"]])
    assert_type(pa.time64("ns").unit, Literal["ns"])
    assert_type(pa.type_for_alias("time64[ns]"), pa.Time64Type[Literal["ns"]])
    assert_type(lib.ensure_type("time64[ns]"), pa.Time64Type[Literal["ns"]])


def test_duration_units():
    assert_type(pa.duration("s"), pa.DurationType[Literal["s"]])
    assert_type(pa.duration("s").unit, Literal["s"])
    assert_type(pa.type_for_alias("duration[s]"), pa.DurationType[Literal["s"]])
    assert_type(lib.ensure_type("duration[s]"), pa.DurationType[Literal["s"]])
    assert_type(pa.duration("ms"), pa.DurationType[Literal["ms"]])
    assert_type(pa.duration("ms").unit, Literal["ms"])
    assert_type(pa.type_for_alias("duration[ms]"), pa.DurationType[Literal["ms"]])
    assert_type(lib.ensure_type("duration[ms]"), pa.DurationType[Literal["ms"]])
    assert_type(pa.duration("us"), pa.DurationType[Literal["us"]])
    assert_type(pa.duration("us").unit, Literal["us"])
    assert_type(pa.type_for_alias("duration[us]"), pa.DurationType[Literal["us"]])
    assert_type(lib.ensure_type("duration[us]"), pa.DurationType[Literal["us"]])
    assert_type(pa.duration("ns"), pa.DurationType[Literal["ns"]])
    assert_type(pa.duration("ns").unit, Literal["ns"])
    assert_type(pa.type_for_alias("duration[ns]"), pa.DurationType[Literal["ns"]])
    assert_type(lib.ensure_type("duration[ns]"), pa.DurationType[Literal["ns"]])


def test_timestamp_units():
    assert_type(pa.timestamp("s"), pa.TimestampType[Literal["s"], None])
    assert_type(pa.timestamp("s").unit, Literal["s"])
    assert_type(pa.type_for_alias("timestamp[s]"), pa.TimestampType[Literal["s"], None])
    assert_type(lib.ensure_type("timestamp[s]"), pa.TimestampType[Literal["s"], None])
    assert_type(pa.timestamp("ms"), pa.TimestampType[Literal["ms"], None])
    assert_type(pa.timestamp("ms").unit, Literal["ms"])
    assert_type(pa.type_for_alias("timestamp[ms]"), pa.TimestampType[Literal["ms"], None])
    assert_type(lib.ensure_type("timestamp[ms]"), pa.TimestampType[Literal["ms"], None])
    assert_type(pa.timestamp("us"), pa.TimestampType[Literal["us"], None])
    assert_type(pa.timestamp("us").unit, Literal["us"])
    assert_type(pa.type_for_alias("timestamp[us]"), pa.TimestampType[Literal["us"], None])
    assert_type(lib.ensure_type("timestamp[us]"), pa.TimestampType[Literal["us"], None])
    assert_type(pa.timestamp("ns"), pa.TimestampType[Literal["ns"], None])
    assert_type(pa.timestamp("ns").unit, Literal["ns"])
    assert_type(pa.type_for_alias("timestamp[ns]"), pa.TimestampType[Literal["ns"], None])
    assert_type(lib.ensure_type("timestamp[ns]"), pa.TimestampType[Literal["ns"], None])


def test_decimal32():
    assert_type(pa.decimal32(5).scale, Literal[0])
    dtype = pa.decimal32(8, 2)
    assert_type(dtype, pa.Decimal32Type[int, int])
    assert_type(dtype.precision, int)
    assert_type(dtype.scale, int)


def test_decimal64():
    assert_type(pa.decimal64(5).scale, Literal[0])
    dtype = pa.decimal64(8, 2)
    assert_type(dtype, pa.Decimal64Type[int, int])
    assert_type(dtype.precision, int)
    assert_type(dtype.scale, int)


def test_decimal128():
    assert_type(pa.decimal128(5).scale, Literal[0])
    dtype = pa.decimal128(8, 2)
    assert_type(dtype, pa.Decimal128Type[int, int])
    assert_type(dtype.precision, int)
    assert_type(dtype.scale, int)


def test_decimal256():
    assert_type(pa.decimal256(5).scale, Literal[0])
    dtype = pa.decimal256(8, 2)
    assert_type(dtype, pa.Decimal256Type[int, int])
    assert_type(dtype.precision, int)
    assert_type(dtype.scale, int)


def test_temporal_constraints():
    assert_type(pa.timestamp("s").tz, None)
    assert_type(pa.timestamp("ns", tz="UTC"), pa.TimestampType[Literal["ns"], str])
    assert_type(pa.timestamp("us", tz="UTC").tz, str)
    pa.timestamp("day")  # E: invalid-argument-type
    pa.time32("ns")  # E: invalid-argument-type
    pa.time64("ms")  # E: invalid-argument-type
    pa.duration("minutes")  # E: invalid-argument-type


def test_fixed_width_constraints():
    assert_type(pa.binary(-1), lib.BinaryType)
    assert_type(pa.binary(4), pa.FixedSizeBinaryType)
    pa.binary("4")  # E: no-matching-overload
    pa.decimal128("8")  # E: invalid-argument-type
    pa.decimal256(12, "2")  # E: invalid-argument-type


def test_dynamic_alias():
    name = input()
    assert_type(pa.type_for_alias(name), pa.DataType)
    assert_type(lib.ensure_type(name), pa.DataType)
    assert_type(lib.ensure_type(pa.int64()), lib.Int64Type)
    assert_type(lib.ensure_type(None, allow_none=True), None)
    lib.ensure_type(None)  # E: no-matching-overload
