import datetime as dt

from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import pyarrow as pa

from pyarrow import lib
from typing_extensions import assert_type


if TYPE_CHECKING:
    import numpy as np

    from pyarrow.__lib_pxi.scalar import NullableCollection


def test_scalar_values_and_cast():
    assert_type(pa.NA, pa.NullScalar)
    assert_type(pa.scalar(None), pa.NullScalar)
    assert_type(pa.scalar(None, pa.null()).as_py(), None)
    assert_type(pa.scalar(True), pa.BooleanScalar)
    assert_type(pa.scalar(3.5), pa.DoubleScalar)
    assert_type(pa.scalar(Decimal("1.25")), pa.Decimal128Scalar)
    pool = pa.default_memory_pool()
    value = pa.scalar(4, from_pandas=False, memory_pool=pool)
    assert_type(value, pa.Int64Scalar)
    assert_type(value.type, lib.Int64Type)
    assert_type(value.as_py(), int)
    assert_type(value.is_valid, bool)
    assert_type(value.validate(full=True), None)
    assert_type(value.equals(pa.scalar(5)), bool)
    assert_type(hash(value), int)
    narrowed = value.cast(pa.int8(), safe=False, memory_pool=pool)
    assert_type(narrowed, pa.Scalar[lib.Int8Type])
    assert_type(narrowed.as_py(), int)
    assert_type(value.cast(None), pa.Int64Scalar)
    value.cast(123)  # E: no-matching-overload
    value.validate(True)  # E: too-many-positional-arguments
    value.equals(4)  # E: invalid-argument-type
    value.as_py(maps_as_pydicts="ignore")  # E: no-matching-overload
    pa.scalar(1, type=5)  # E: no-matching-overload
    pa.scalar(1, pa.int32(), True)  # E: no-matching-overload


def test_scalar_numeric_widths():
    assert_type(pa.scalar(False, pa.bool_()), pa.BooleanScalar)
    assert_type(pa.scalar(False).as_py(), bool)
    assert_type(pa.scalar(7, pa.int8()), pa.Int8Scalar)
    assert_type(pa.scalar(7, pa.int16()), pa.Int16Scalar)
    assert_type(pa.scalar(-7, pa.int32()), pa.Int32Scalar)
    assert_type(pa.scalar(-7, pa.int64()), pa.Int64Scalar)
    assert_type(pa.scalar(7, pa.uint8()), pa.UInt8Scalar)
    assert_type(pa.scalar(7, pa.uint16()), pa.UInt16Scalar)
    assert_type(pa.scalar(7, pa.uint32()), pa.UInt32Scalar)
    assert_type(pa.scalar(7, pa.uint64()), pa.UInt64Scalar)
    assert_type(pa.scalar(7, pa.uint64()).as_py(), int)
    assert_type(pa.scalar(1.5, pa.float16()), pa.HalfFloatScalar)
    assert_type(pa.scalar(1.5, pa.float32()), pa.FloatScalar)
    assert_type(pa.scalar(1.5, pa.float64()), pa.DoubleScalar)
    assert_type(pa.scalar(1.5, pa.float32()).as_py(), float)


def test_scalar_decimal_precision_and_scale():
    price = Decimal("1.50")
    small = pa.scalar(price, pa.decimal32(5, 2))
    assert_type(small, pa.Decimal32Scalar[int, int])
    assert_type(small.as_py(), Decimal)
    assert_type(pa.scalar(price, pa.decimal64(12, 2)), pa.Decimal64Scalar[int, int])
    assert_type(pa.scalar(price, pa.decimal128(20, 2)), pa.Decimal128Scalar[int, int])
    wide = pa.scalar(price, pa.decimal256(50, 2))
    assert_type(wide, pa.Decimal256Scalar[int, int])
    assert_type(wide.type.precision, int)
    assert_type(wide.type.scale, int)
    assert_type(wide.as_py(), Decimal)


def test_temporal_scalar_values():
    day = dt.date(2024, 4, 30)
    time = dt.time(10, 30)
    instant = dt.datetime.combine(day, time)
    elapsed = dt.timedelta(seconds=15)
    interval = pa.MonthDayNano((1, 2, 3))
    assert_type(pa.scalar(day), pa.Date32Scalar)
    assert_type(pa.scalar(time), pa.Time64Scalar[Literal["us"]])
    assert_type(pa.scalar(instant), pa.TimestampScalar[Literal["us"]])
    assert_type(pa.scalar(elapsed), pa.DurationScalar[Literal["us"]])
    assert_type(pa.scalar(interval), pa.MonthDayNanoIntervalScalar)
    date32 = pa.scalar(day, pa.date32())
    date64 = pa.scalar(day, pa.date64())
    assert_type(date32, pa.Date32Scalar)
    assert_type(date64, pa.Date64Scalar)
    assert_type(date32.value, int | None)
    assert_type(date64.value, int | None)
    assert_type(date32.as_py(), dt.date)
    assert_type(date64.as_py(), dt.date)
    time32 = pa.scalar(time, pa.time32("ms"))
    time64 = pa.scalar(time, pa.time64("ns"))
    assert_type(time32, pa.Time32Scalar[Literal["ms"]])
    assert_type(time64, pa.Time64Scalar[Literal["ns"]])
    assert_type(time32.value, int | None)
    assert_type(time64.value, int | None)
    assert_type(time32.as_py(), dt.time)
    assert_type(time64.as_py(), dt.time)
    timestamp = pa.scalar(instant, pa.timestamp("ms", tz="UTC"))
    assert_type(timestamp, pa.TimestampScalar[Literal["ms"], str])
    assert_type(timestamp.value, int | None)
    assert_type(timestamp.as_py(), dt.datetime)
    duration = pa.scalar(elapsed, pa.duration("s"))
    assert_type(duration, pa.DurationScalar[Literal["s"]])
    assert_type(duration.value, int | None)
    assert_type(duration.as_py(), dt.timedelta)
    months = pa.scalar(interval, pa.month_day_nano_interval())
    assert_type(months, pa.MonthDayNanoIntervalScalar)
    assert_type(months.value, pa.MonthDayNano | None)
    assert_type(months.as_py(), pa.MonthDayNano)


def test_binary_and_text_buffers():
    assert_type(pa.scalar("x"), pa.StringScalar)
    assert_type(pa.scalar(b"x"), pa.BinaryScalar)
    text = pa.scalar("x", type=pa.string())
    large_text = pa.scalar("x", pa.large_string())
    text_view = pa.scalar("x", pa.string_view())
    data = pa.scalar(b"x", pa.binary())
    fixed = pa.scalar(b"xx", pa.binary(2))
    large_data = pa.scalar(b"x", pa.large_binary())
    data_view = pa.scalar(b"x", pa.binary_view())
    assert_type(text, pa.StringScalar)
    assert_type(large_text, pa.LargeStringScalar)
    assert_type(text_view, pa.StringViewScalar)
    assert_type(data, pa.BinaryScalar)
    assert_type(fixed, pa.FixedSizeBinaryScalar)
    assert_type(large_data, pa.LargeBinaryScalar)
    assert_type(data_view, pa.BinaryViewScalar)
    assert_type(text.as_py(), str)
    assert_type(text_view.as_py(), str)
    assert_type(large_text.as_py(), str)
    assert_type(data.as_py(), bytes)
    assert_type(large_data.as_py(), bytes)
    assert_type(data_view.as_py(), bytes)
    assert_type(fixed.as_py(), bytes)
    assert_type(text.as_buffer(), pa.Buffer | None)
    assert_type(large_text.as_buffer(), pa.Buffer | None)
    assert_type(text_view.as_buffer(), pa.Buffer | None)
    assert_type(data.as_buffer(), pa.Buffer | None)
    assert_type(large_data.as_buffer(), pa.Buffer | None)
    assert_type(data_view.as_buffer(), pa.Buffer | None)
    assert_type(fixed.as_buffer(), pa.Buffer | None)
    pa.scalar(2).as_buffer()  # E: missing-attribute


def test_nullable_list_inference():
    assert_type(pa.scalar([True, None]), pa.ListScalar[lib.BoolType])
    assert_type(pa.scalar([7, None]), pa.ListScalar[lib.Int64Type])
    assert_type(pa.scalar([1.5, None]), pa.ListScalar[lib.Float64Type])
    assert_type(pa.scalar([Decimal("0.1")]), pa.ListScalar[pa.Decimal128Type])
    assert_type(pa.scalar([b"x", None]), pa.ListScalar[lib.BinaryType])
    assert_type(pa.scalar(["x", None]), pa.ListScalar[lib.StringType])
    assert_type(pa.scalar([dt.date(2020, 1, 1)]), pa.ListScalar[lib.Date32Type])
    assert_type(pa.scalar([dt.time(11, 10)]), pa.ListScalar[pa.Time64Type[Literal["us"]]])
    assert_type(
        pa.scalar([dt.datetime(2020, 1, 1)]), pa.ListScalar[pa.TimestampType[Literal["us"]]]
    )
    assert_type(pa.scalar([dt.timedelta(days=2)]), pa.ListScalar[pa.DurationType[Literal["us"]]])
    assert_type(
        pa.scalar([pa.MonthDayNano((1, 2, 3))]), pa.ListScalar[lib.MonthDayNanoIntervalType]
    )
    assert_type(pa.scalar([[1], [2]]), pa.ListScalar[Any])


def test_list_scalar_elements():
    values = pa.scalar([1, None], pa.list_(pa.int16()))
    assert_type(values, pa.ListScalar[lib.Int16Type])
    assert_type(values.type, pa.ListType[lib.Int16Type])
    assert_type(values.values, pa.Array[pa.Scalar[lib.Int16Type]] | None)
    assert_type(len(values), int)
    assert_type(values[0], pa.Scalar[lib.Int16Type])
    assert_type(next(iter(values)), pa.Scalar[lib.Int16Type])
    assert_type(values.as_py(), list[int | None])
    values["0"]  # E: invalid-argument-type
    fixed = pa.scalar([1, 2], pa.list_(pa.int32(), 2))
    assert_type(fixed, pa.FixedSizeListScalar[lib.Int32Type, int])
    assert_type(fixed.values, pa.Array[pa.Scalar[lib.Int32Type]] | None)
    assert_type(len(fixed), int)
    assert_type(fixed[1], pa.Scalar[lib.Int32Type])
    assert_type(next(iter(fixed)), pa.Scalar[lib.Int32Type])
    assert_type(fixed.as_py(), list[int | None])
    large = pa.scalar(["abc"], pa.large_list(pa.string()))
    assert_type(large, pa.LargeListScalar[lib.StringType])
    assert_type(large.values, pa.Array[pa.Scalar[lib.StringType]] | None)
    assert_type(len(large), int)
    assert_type(large[0], pa.Scalar[lib.StringType])
    assert_type(next(iter(large)), pa.Scalar[lib.StringType])
    assert_type(large.as_py(), list[str | None])
    view = pa.scalar([2.5], pa.list_view(pa.float64()))
    assert_type(view, pa.ListViewScalar[lib.Float64Type])
    assert_type(view.values, pa.Array[pa.Scalar[lib.Float64Type]] | None)
    assert_type(len(view), int)
    assert_type(view[0], pa.Scalar[lib.Float64Type])
    assert_type(next(iter(view)), pa.Scalar[lib.Float64Type])
    assert_type(view.as_py(), list[float | None])
    wide_view = pa.scalar([b"x"], pa.large_list_view(pa.binary()))
    assert_type(wide_view, pa.LargeListViewScalar[lib.BinaryType])
    assert_type(wide_view.values, pa.Array[pa.Scalar[lib.BinaryType]] | None)
    assert_type(len(wide_view), int)
    assert_type(wide_view[0], pa.Scalar[lib.BinaryType])
    assert_type(next(iter(wide_view)), pa.Scalar[lib.BinaryType])
    assert_type(wide_view.as_py(), list[bytes | None])


def test_struct_and_map_scalars():
    row = pa.scalar({"x": 1})
    assert_type(row, pa.StructScalar)
    assert_type(pa.scalar({"x": 1}, pa.struct([("x", pa.int32())])), pa.StructScalar)
    assert_type(row["x"], pa.Scalar[Any])
    assert_type(row[0], pa.Scalar[Any])
    assert_type(next(iter(row)), str)
    assert_type(len(row), int)
    assert_type(row.as_py(), dict[str, Any])
    row[None]  # E: invalid-argument-type
    pairs = pa.scalar([("a", 2), ("b", None)], pa.map_(pa.string(), pa.int32()))
    assert_type(pairs, pa.MapScalar[lib.StringType, lib.Int32Type])
    assert_type(pairs.values, pa.StructArray | None)
    assert_type(pairs.keys(), list[Any])
    assert_type(len(pairs), int)
    assert_type(pairs[0], tuple[pa.Scalar[lib.StringType], pa.Scalar[lib.Int32Type]])
    assert_type(pairs["a"], pa.Scalar[lib.Int32Type])
    assert_type(pairs[b"a"], pa.Scalar[lib.Int32Type])
    for entry in pairs:
        assert_type(entry, tuple[str, int | None])
    assert_type(pairs.as_py(), list[tuple[str, int | None]])
    assert_type(pairs.as_py(maps_as_pydicts="lossy"), dict[str, int | None])
    assert_type(pairs.as_py(maps_as_pydicts="strict"), dict[str, int | None])
    pairs[1.5]  # E: invalid-argument-type


def test_encoded_and_union_scalars():
    dtype = pa.dictionary(pa.int16(), pa.string())
    tag = pa.scalar("one", dtype)
    assert_type(tag, pa.DictionaryScalar[lib.Int16Type, lib.StringType])
    assert_type(tag.index, pa.Scalar[lib.Int16Type])
    assert_type(tag.value, pa.Scalar[lib.StringType])
    assert_type(tag.dictionary, pa.Array[pa.Scalar[lib.StringType]])
    assert_type(tag.as_py(), str)
    assert_type(pa.scalar(["one", None], pa.list_(dtype)).as_py(), list[str | None])
    run_type = pa.run_end_encoded(pa.int32(), pa.string())
    assert_type(pa.scalar(None, run_type), pa.RunEndEncodedScalar[lib.Int32Type, lib.StringType])
    encoded = pa.RunEndEncodedArray.from_arrays(pa.array([2], pa.int32()), pa.array(["one"]))
    assert_type(encoded[0].value, pa.Scalar[lib.StringType] | None)
    assert_type(encoded[0].as_py(), str)
    tagged = pa.sparse_union([pa.field("i", pa.int32())])
    assert_type(pa.scalar(None, tagged), pa.UnionScalar)
    item = pa.UnionArray.from_sparse(pa.array([0], pa.int8()), [pa.array([7])])[0]
    assert_type(item.type_code, int)
    assert_type(item.value, pa.Scalar[Any] | None)


def test_extension_and_generic_scalars():
    flag = pa.scalar(1, pa.bool8())
    assert_type(flag, pa.Bool8Scalar)
    assert_type(flag.as_py(), bool)
    doc = pa.scalar("{}", pa.json_())
    assert_type(doc, pa.JsonScalar)
    assert_type(doc.as_py(), str)
    key = pa.scalar(bytes(16), pa.uuid())
    assert_type(key, pa.UuidScalar)
    assert_type(key.as_py(), UUID)
    opaque = pa.opaque(pa.int8(), "counter", "demo")
    assert_type(pa.scalar(3, opaque), pa.OpaqueScalar)
    wrapped = pa.ExtensionScalar.from_storage(opaque, pa.scalar(3, pa.int8()))
    assert_type(wrapped, pa.ExtensionScalar)
    assert_type(wrapped.value, pa.Scalar[Any] | None)
    pa.ExtensionScalar.from_storage(pa.int32(), 1)  # E: invalid-argument-type
    tensor = pa.scalar([1, 2], pa.fixed_shape_tensor(pa.int32(), [2]))
    assert_type(tensor, lib.FixedShapeTensorScalar)
    assert_type(tensor.to_numpy(), np.ndarray)
    assert_type(tensor.to_tensor(), pa.Tensor)
    assert_type(tensor.__dlpack__(max_version=(1, 0), copy=False), Any)
    assert_type(tensor.__dlpack_device__(), tuple[int, int])
    inferred = pa.infer_type([1, 2])
    assert_type(pa.scalar(1, inferred), pa.Scalar[pa.DataType])
    items: NullableCollection[str] = ["a", None]
    assert_type(pa.scalar(items), pa.ListScalar[lib.StringType])


def test_scalar_operators_and_protocols():
    num = pa.scalar(10, pa.int64())
    arr = pa.array([1, 2, 3])
    chunked = pa.chunked_array([[1, 2], [3]])
    assert_type(abs(num), pa.Int64Scalar)
    assert_type(-num, pa.Int64Scalar)
    assert_type(num + 1, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num + num, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(
        num + arr,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        num + chunked,
        pa.ChunkedArray[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(num - 1, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num * 2, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num / 2, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num**2, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num & 3, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num | 3, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num ^ 3, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num << 1, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(num >> 1, pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar)
    assert_type(bool(pa.scalar(True)), bool)
    assert_type([10, 20, 30][pa.scalar(1, pa.int32())], int)
    assert_type(pa.scalar(1.5).__float__(), float)
    _as_float: float = float(pa.scalar(1.5))
    assert_type(int(pa.scalar(1.5)), int)
    assert_type(bytes(pa.scalar(b"abc")), bytes)
    assert_type(memoryview(pa.scalar(b"abc")), memoryview)
    assert_type(memoryview(pa.scalar("abc")), memoryview)


def test_bare_scalar_defaults_to_data_type():
    def identity(s: pa.Scalar) -> pa.Scalar:
        return s

    out = identity(pa.scalar(1))
    assert_type(out, pa.Scalar[pa.DataType])
    assert_type(out.type, pa.DataType)
