from typing import Any, Literal

import pyarrow as pa
import pyarrow.lib as lib
import pyarrow.types as types

from typing_extensions import assert_type


def test_is_null():
    dtype = pa.type_for_alias(input())
    if types.is_null(dtype):
        assert_type(dtype, lib.NullType)


def test_is_int8():
    dtype = pa.type_for_alias(input())
    if types.is_int8(dtype):
        assert_type(dtype, lib.Int8Type)


def test_is_int16():
    dtype = pa.type_for_alias(input())
    if types.is_int16(dtype):
        assert_type(dtype, lib.Int16Type)


def test_is_int32():
    dtype = pa.type_for_alias(input())
    if types.is_int32(dtype):
        assert_type(dtype, lib.Int32Type)


def test_is_int64():
    dtype = pa.type_for_alias(input())
    if types.is_int64(dtype):
        assert_type(dtype, lib.Int64Type)


def test_is_uint8():
    dtype = pa.type_for_alias(input())
    if types.is_uint8(dtype):
        assert_type(dtype, lib.UInt8Type)


def test_is_uint16():
    dtype = pa.type_for_alias(input())
    if types.is_uint16(dtype):
        assert_type(dtype, lib.UInt16Type)


def test_is_uint32():
    dtype = pa.type_for_alias(input())
    if types.is_uint32(dtype):
        assert_type(dtype, lib.Uint32Type)


def test_is_uint64():
    dtype = pa.type_for_alias(input())
    if types.is_uint64(dtype):
        assert_type(dtype, lib.UInt64Type)


def test_is_float16():
    dtype = pa.type_for_alias(input())
    if types.is_float16(dtype):
        assert_type(dtype, lib.Float16Type)


def test_is_float32():
    dtype = pa.type_for_alias(input())
    if types.is_float32(dtype):
        assert_type(dtype, lib.Float32Type)


def test_is_float64():
    dtype = pa.type_for_alias(input())
    if types.is_float64(dtype):
        assert_type(dtype, lib.Float64Type)


def test_is_string():
    dtype = pa.type_for_alias(input())
    if types.is_string(dtype):
        assert_type(dtype, lib.StringType)


def test_is_binary():
    dtype = pa.type_for_alias(input())
    if types.is_binary(dtype):
        assert_type(dtype, lib.BinaryType)


def test_is_binary_view():
    dtype = pa.type_for_alias(input())
    if types.is_binary_view(dtype):
        assert_type(dtype, lib.BinaryViewType)


def test_is_string_view():
    dtype = pa.type_for_alias(input())
    if types.is_string_view(dtype):
        assert_type(dtype, lib.StringViewType)


def test_is_large_string():
    dtype = pa.type_for_alias(input())
    if types.is_large_string(dtype):
        assert_type(dtype, lib.LargeStringType)


def test_is_large_binary():
    dtype = pa.type_for_alias(input())
    if types.is_large_binary(dtype):
        assert_type(dtype, lib.LargeBinaryType)


def test_is_date32():
    dtype = pa.type_for_alias(input())
    if types.is_date32(dtype):
        assert_type(dtype, lib.Date32Type)


def test_is_date64():
    dtype = pa.type_for_alias(input())
    if types.is_date64(dtype):
        assert_type(dtype, lib.Date64Type)


def test_is_boolean():
    dtype = pa.type_for_alias(input())
    if types.is_boolean(dtype):
        assert_type(dtype, lib.BoolType)


def test_is_unicode():
    dtype = pa.type_for_alias(input())
    if types.is_unicode(dtype):
        assert_type(dtype, lib.StringType)


def test_is_large_unicode():
    dtype = pa.type_for_alias(input())
    if types.is_large_unicode(dtype):
        assert_type(dtype, lib.LargeStringType)


def test_is_list():
    dtype = pa.type_for_alias(input())
    if types.is_list(dtype):
        assert_type(dtype, pa.ListType[Any])


def test_is_large_list():
    dtype = pa.type_for_alias(input())
    if types.is_large_list(dtype):
        assert_type(dtype, pa.LargeListType[Any])


def test_is_list_view():
    dtype = pa.type_for_alias(input())
    if types.is_list_view(dtype):
        assert_type(dtype, pa.ListViewType[Any])


def test_is_large_list_view():
    dtype = pa.type_for_alias(input())
    if types.is_large_list_view(dtype):
        assert_type(dtype, pa.LargeListViewType[Any])


def test_is_fixed_size_list():
    dtype = pa.type_for_alias(input())
    if types.is_fixed_size_list(dtype):
        assert_type(dtype, pa.FixedSizeListType[Any, Any])


def test_is_map():
    dtype = pa.type_for_alias(input())
    if types.is_map(dtype):
        assert_type(dtype, pa.MapType[Any, Any, Any])


def test_is_struct():
    dtype = pa.type_for_alias(input())
    if types.is_struct(dtype):
        assert_type(dtype, pa.StructType)


def test_is_run_end_encoded():
    dtype = pa.type_for_alias(input())
    if types.is_run_end_encoded(dtype):
        assert_type(dtype, pa.RunEndEncodedType[Any, Any])


def test_is_dictionary():
    dtype = pa.type_for_alias(input())
    if types.is_dictionary(dtype):
        assert_type(dtype, pa.DictionaryType[Any, Any, Any])


def test_is_time32():
    dtype = pa.type_for_alias(input())
    if types.is_time32(dtype):
        assert_type(dtype, pa.Time32Type[Any])


def test_is_time64():
    dtype = pa.type_for_alias(input())
    if types.is_time64(dtype):
        assert_type(dtype, pa.Time64Type[Any])


def test_is_duration():
    dtype = pa.type_for_alias(input())
    if types.is_duration(dtype):
        assert_type(dtype, pa.DurationType[Any])


def test_is_timestamp():
    dtype = pa.type_for_alias(input())
    if types.is_timestamp(dtype):
        assert_type(dtype, pa.TimestampType[Any, Any])


def test_is_fixed_size_binary():
    dtype = pa.type_for_alias(input())
    if types.is_fixed_size_binary(dtype):
        assert_type(dtype, pa.FixedSizeBinaryType)


def test_is_decimal32():
    dtype = pa.type_for_alias(input())
    if types.is_decimal32(dtype):
        assert_type(dtype, pa.Decimal32Type[Any, Any])


def test_is_decimal64():
    dtype = pa.type_for_alias(input())
    if types.is_decimal64(dtype):
        assert_type(dtype, pa.Decimal64Type[Any, Any])


def test_is_decimal128():
    dtype = pa.type_for_alias(input())
    if types.is_decimal128(dtype):
        assert_type(dtype, pa.Decimal128Type[Any, Any])


def test_is_decimal256():
    dtype = pa.type_for_alias(input())
    if types.is_decimal256(dtype):
        assert_type(dtype, pa.Decimal256Type[Any, Any])


def test_is_interval():
    dtype = pa.type_for_alias(input())
    if types.is_interval(dtype):
        assert_type(dtype, lib.MonthDayNanoIntervalType)


def test_is_union():
    dtype = pa.type_for_alias(input())
    if types.is_union(dtype):
        assert_type(dtype, pa.SparseUnionType | pa.DenseUnionType)


def test_is_signed_integer():
    dtype = pa.type_for_alias(input())
    if types.is_signed_integer(dtype):
        assert_type(dtype, lib.Int8Type | lib.Int16Type | lib.Int32Type | lib.Int64Type)


def test_is_unsigned_integer():
    dtype = pa.type_for_alias(input())
    if types.is_unsigned_integer(dtype):
        assert_type(dtype, lib.UInt8Type | lib.UInt16Type | lib.Uint32Type | lib.UInt64Type)


def test_is_integer():
    dtype = pa.type_for_alias(input())
    if types.is_integer(dtype):
        assert_type(
            dtype,
            lib.Int8Type
            | lib.Int16Type
            | lib.Int32Type
            | lib.Int64Type
            | lib.UInt8Type
            | lib.UInt16Type
            | lib.Uint32Type
            | lib.UInt64Type,
        )


def test_is_floating():
    dtype = pa.type_for_alias(input())
    if types.is_floating(dtype):
        assert_type(dtype, lib.Float16Type | lib.Float32Type | lib.Float64Type)


def test_is_decimal():
    dtype = pa.type_for_alias(input())
    if types.is_decimal(dtype):
        assert_type(
            dtype,
            pa.Decimal32Type[Any, Any]
            | pa.Decimal64Type[Any, Any]
            | pa.Decimal128Type[Any, Any]
            | pa.Decimal256Type[Any, Any],
        )


def test_is_time():
    dtype = pa.type_for_alias(input())
    if types.is_time(dtype):
        assert_type(dtype, pa.Time32Type[Any] | pa.Time64Type[Any])


def test_is_date():
    dtype = pa.type_for_alias(input())
    if types.is_date(dtype):
        assert_type(dtype, lib.Date32Type | lib.Date64Type)


def test_is_temporal():
    dtype = pa.type_for_alias(input())
    if types.is_temporal(dtype):
        assert_type(
            dtype,
            lib.Date32Type
            | lib.Date64Type
            | pa.Time32Type[Any]
            | pa.Time64Type[Any]
            | pa.DurationType[Any]
            | pa.TimestampType[Any, Any]
            | lib.MonthDayNanoIntervalType,
        )


def test_is_nested():
    dtype = pa.type_for_alias(input())
    if types.is_nested(dtype):
        assert_type(
            dtype,
            pa.ListType[Any]
            | pa.LargeListType[Any]
            | pa.ListViewType[Any]
            | pa.LargeListViewType[Any]
            | pa.FixedSizeListType[Any, Any]
            | pa.MapType[Any, Any, Any]
            | pa.StructType
            | pa.SparseUnionType
            | pa.DenseUnionType,
        )


def test_is_primitive():
    assert_type(types.is_primitive(pa.int32()), bool)
    types.is_primitive(42)  # E: invalid-argument-type


def test_narrow_union_both_branches():
    def as_string(dtype: lib.StringType) -> pa.Field[lib.StringType]:
        return pa.field("label", dtype)

    dtype = pa.bool_() if input() else pa.string()
    if types.is_boolean(dtype):
        assert_type(dtype, lib.BoolType)
        as_string(dtype)  # E: invalid-argument-type
    else:
        assert_type(as_string(dtype).type, lib.StringType)


def test_types_enum():
    assert_type(types.TypesEnum(1), types.TypesEnum)
    assert_type(types.TypesEnum.INT64, Literal[types.TypesEnum.INT64])
    assert_type(types.TypesEnum.STRING_VIEW, Literal[types.TypesEnum.STRING_VIEW])
    assert_type(types.TypesEnum.DECIMAL32, Literal[types.TypesEnum.DECIMAL32])
    assert_type(types.TypesEnum.INTERVAL_MONTHS, Literal[types.TypesEnum.INTERVAL_MONTHS])
    assert_type(int(types.TypesEnum.BOOL), int)
