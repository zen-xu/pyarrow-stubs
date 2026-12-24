from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import numpy as np
import pyarrow as pa
import pytest

from pyarrow import lib
from typing_extensions import assert_type


@pytest.mark.parametrize(
    "alias, dtype, value, scalar_class, array_class",
    [
        ("boolean", pa.bool_(), True, pa.BooleanScalar, pa.BooleanArray),
        ("i1", pa.int8(), -7, pa.Int8Scalar, pa.Int8Array),
        ("i2", pa.int16(), -300, pa.Int16Scalar, pa.Int16Array),
        ("i4", pa.int32(), -(2**20), pa.Int32Scalar, pa.Int32Array),
        ("i8", pa.int64(), -(2**40), pa.Int64Scalar, pa.Int64Array),
        ("u1", pa.uint8(), 255, pa.UInt8Scalar, pa.UInt8Array),
        ("u2", pa.uint16(), 65535, pa.UInt16Scalar, pa.UInt16Array),
        ("u4", pa.uint32(), 2**32 - 1, pa.UInt32Scalar, pa.UInt32Array),
        ("u8", pa.uint64(), 2**64 - 1, pa.UInt64Scalar, pa.UInt64Array),
        ("f2", pa.float16(), 1.5, pa.HalfFloatScalar, pa.HalfFloatArray),
        ("f4", pa.float32(), 1.5, pa.FloatScalar, pa.FloatArray),
        ("f8", pa.float64(), 1.5, pa.DoubleScalar, pa.DoubleArray),
        ("utf8", pa.string(), "α", pa.StringScalar, pa.StringArray),
        ("large_utf8", pa.large_string(), "α", pa.LargeStringScalar, pa.LargeStringArray),
        ("string_view", pa.string_view(), "α", pa.StringViewScalar, pa.StringViewArray),
        ("binary", pa.binary(), b"\xff", pa.BinaryScalar, pa.BinaryArray),
        ("binary_view", pa.binary_view(), b"\xff", pa.BinaryViewScalar, pa.BinaryViewArray),
        ("large_binary", pa.large_binary(), b"\xff", pa.LargeBinaryScalar, pa.LargeBinaryArray),
        ("date32[day]", pa.date32(), date(2024, 2, 29), pa.Date32Scalar, pa.Date32Array),
        ("date64[ms]", pa.date64(), date(1969, 12, 31), pa.Date64Scalar, pa.Date64Array),
        ("time32[s]", pa.time32("s"), time(5, 30), pa.Time32Scalar, pa.Time32Array),
        ("time64[us]", pa.time64("us"), time(0, 0, 0, 1), pa.Time64Scalar, pa.Time64Array),
        ("duration[s]", pa.duration("s"), timedelta(days=-1), pa.DurationScalar, pa.DurationArray),
    ],
)
def test_alias_scalar_and_nullable_array(
    alias: str,
    dtype: pa.DataType,
    value: object,
    scalar_class: type[pa.Scalar],
    array_class: type[pa.Array],
):
    resolved = assert_type(pa.type_for_alias(alias), pa.DataType)
    assert isinstance(resolved, pa.DataType) and resolved == dtype
    scalar = pa.scalar(value, dtype)
    values = pa.array([value, None], resolved)
    if TYPE_CHECKING:
        assert_type(scalar, pa.Scalar[pa.DataType])
        assert_type(values, pa.Array[pa.Scalar[pa.DataType]])
    assert isinstance(scalar, scalar_class) and scalar.as_py() == value
    assert isinstance(values, array_class) and values.type == dtype
    assert values[0].equals(scalar)
    assert isinstance(values[1], scalar_class) and not values[1].is_valid
    assert values.to_pylist() == [value, None]


def test_inference_mask_and_selection():
    values = assert_type(pa.array([4, 5, 6], mask=[False, True, False]), pa.Int64Array)
    assert isinstance(values, pa.Int64Array)
    assert assert_type(values.to_pylist(), list[int | None]) == [4, None, 6]
    total = assert_type(values.sum(), pa.Int64Scalar)
    assert isinstance(total, pa.Int64Scalar) and assert_type(total.as_py(), int) == 10
    selected = assert_type(
        values.filter([None, False, True], null_selection_behavior="emit_null"), pa.Int64Array
    )
    assert isinstance(selected, pa.Int64Array) and selected.to_pylist() == [None, 6]
    with pytest.raises(pa.ArrowIndexError):
        values.take([len(values)])


def test_timestamp_units_and_timezone():
    dtype = pa.timestamp("ms", tz="UTC")
    stamps = pa.chunked_array([[1250], [None, -1]], dtype)
    first = next(stamps.iterchunks())
    last = stamps[-1]
    if TYPE_CHECKING:
        assert_type(dtype, pa.TimestampType[Literal["ms"], str])
        assert_type(first, pa.TimestampArray[Literal["ms"], str])
        assert_type(last, pa.TimestampScalar[Literal["ms"], str])
    assert isinstance(dtype, pa.TimestampType) and (dtype.unit, dtype.tz) == ("ms", "UTC")
    assert isinstance(first, pa.TimestampArray) and first.type == dtype
    assert isinstance(last, pa.TimestampScalar) and assert_type(last.value, int | None) == -1
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    assert assert_type(last.as_py(), datetime) == epoch - timedelta(milliseconds=1)
    assert stamps.to_pylist() == [epoch + timedelta(milliseconds=1250), None, last.as_py()]


def test_decimal_precision_and_rescaling():
    dtype = pa.decimal64(6, 2)
    price = pa.scalar(Decimal("12.3"), dtype)
    if TYPE_CHECKING:
        assert_type(dtype, pa.Decimal64Type[int, int])
        assert_type(price, pa.Decimal64Scalar[int, int])
    assert isinstance(price, pa.Decimal64Scalar) and price.type == dtype
    assert (dtype.precision, dtype.scale) == (6, 2)
    number = assert_type(price.as_py(), Decimal)
    assert isinstance(number, Decimal) and str(number) == "12.30"
    with pytest.raises(pa.ArrowInvalid):
        pa.scalar(Decimal("12.345"), dtype)


def test_fixed_binary_and_uuid_storage():
    key = UUID("00112233-4455-6677-8899-aabbccddeeff")
    dtype = assert_type(pa.binary(16), pa.FixedSizeBinaryType)
    raw = assert_type(pa.scalar(key.bytes, dtype), pa.FixedSizeBinaryScalar)
    assert isinstance(raw, pa.FixedSizeBinaryScalar) and raw.type.byte_width == 16
    buf = assert_type(raw.as_buffer(), pa.Buffer | None)
    assert isinstance(buf, pa.Buffer) and buf.to_pybytes() == key.bytes
    identifier = assert_type(pa.scalar(key.bytes, pa.uuid()), pa.UuidScalar)
    assert isinstance(identifier, pa.UuidScalar) and identifier.type.storage_type == dtype
    assert assert_type(identifier.as_py(), UUID) == key
    with pytest.raises(pa.ArrowInvalid):
        pa.scalar(b"short", dtype)


def test_list_offsets_distinguish_null_empty_and_null_child():
    offsets = pa.array([0, 2, 2, 3], pa.int32())
    values = pa.array([1, None, 3], pa.int16())
    lists = pa.ListArray.from_arrays(offsets, values, mask=pa.array([False, False, True]))
    if TYPE_CHECKING:
        assert_type(lists, pa.ListArray[pa.ListScalar[lib.Int16Type]])
        assert_type(lists[0], pa.ListScalar[lib.Int16Type])
    assert isinstance(lists, pa.ListArray) and lists.type == pa.list_(pa.int16())
    assert isinstance(lists[0], pa.ListScalar)
    assert assert_type(lists[0].as_py(), list[int | None]) == [1, None]
    rows = assert_type(lists.to_pylist(), list[list[int | None] | None])
    assert rows == [[1, None], [], None]
    lengths = assert_type(lists.value_lengths(), pa.Int32Array)
    assert isinstance(lengths, pa.Int32Array) and lengths.to_pylist() == [2, 0, None]
    flattened = lists.flatten()
    if TYPE_CHECKING:
        assert_type(flattened, pa.Array[pa.Scalar[lib.Int16Type]])
    assert isinstance(flattened, pa.Int16Array) and flattened.to_pylist() == [1, None]
    assert lists.values.equals(values)


def test_list_view_reorders_overlapping_ranges():
    values = pa.array([10, 20, 30])
    offsets = pa.array([1, 0], pa.int32())
    sizes = pa.array([2, 2], pa.int32())
    views = pa.ListViewArray.from_arrays(offsets, sizes, values)
    if TYPE_CHECKING:
        assert_type(views, pa.ListViewArray[lib.Int64Type])
    assert isinstance(views, pa.ListViewArray) and views.type == pa.list_view(pa.int64())
    assert assert_type(views.tolist(), list[list[int | None] | None]) == [[20, 30], [10, 20]]
    assert views.flatten().to_pylist() == [20, 30, 10, 20]


def test_map_pairs_and_strict_conversion():
    dtype = pa.map_(pa.string(), pa.int32())
    pairs = pa.scalar([("a", 1), ("b", None)], dtype)
    if TYPE_CHECKING:
        assert_type(dtype, pa.MapType[lib.StringType, lib.Int32Type, Literal[False]])
        assert_type(pairs, pa.MapScalar[lib.StringType, lib.Int32Type])
        assert_type(pairs["a"], pa.Scalar[lib.Int32Type])
    assert isinstance(pairs, pa.MapScalar) and not dtype.key_field.nullable
    assert isinstance(pairs["a"], pa.Int32Scalar) and pairs["a"].as_py() == 1
    assert assert_type(pairs.as_py(), list[tuple[str, int | None]]) == [("a", 1), ("b", None)]
    mapping = assert_type(pairs.as_py(maps_as_pydicts="strict"), dict[str, int | None])
    assert mapping == {"a": 1, "b": None}
    duplicates = pa.scalar([("a", 1), ("a", 2)], dtype)
    assert duplicates.as_py() == [("a", 1), ("a", 2)]
    with pytest.raises(KeyError, match="duplicate key"):
        duplicates.as_py(maps_as_pydicts="strict")
    maps = pa.array([pairs.as_py(), None], dtype)
    rows = assert_type(maps.to_pylist(), list[list[tuple[str, int | None]] | None])
    assert rows == [[("a", 1), ("b", None)], None]
    dicts = assert_type(
        maps.to_pylist(maps_as_pydicts="strict"), list[dict[str, int | None] | None]
    )
    assert dicts == [mapping, None]
    chunks = pa.chunked_array([maps[:1], maps[1:]], dtype)
    assert assert_type(chunks.to_pylist(), list[list[tuple[str, int | None]] | None]) == rows
    converted = chunks.to_pylist(maps_as_pydicts="strict")
    assert assert_type(converted, list[dict[str, int | None] | None]) == dicts


def test_struct_flatten_propagates_parent_validity():
    rows = assert_type(
        pa.StructArray.from_arrays([pa.array([1, 2])], names=["id"], mask=pa.array([False, True])),
        pa.StructArray,
    )
    assert isinstance(rows, pa.StructArray)
    assert isinstance(assert_type(rows[0], pa.StructScalar), pa.StructScalar)
    assert rows.to_pylist() == [{"id": 1}, None]
    ids = rows.field("id")
    if TYPE_CHECKING:
        assert_type(ids, pa.Array[Any])
    assert ids.to_pylist() == [1, 2]
    (child,) = rows.flatten()
    if TYPE_CHECKING:
        assert_type(child, pa.Array[Any])
    assert isinstance(child, pa.Int64Array) and child.to_pylist() == [1, None]


def test_dense_union_uses_custom_codes_and_offsets():
    codes = pa.array([5, 9, 5], pa.int8())
    offsets = pa.array([1, 0, 0], pa.int32())
    union = assert_type(
        pa.UnionArray.from_dense(
            codes, offsets, [pa.array([1, 2]), pa.array(["x"])], type_codes=[5, 9]
        ),
        pa.UnionArray,
    )
    assert isinstance(union, pa.UnionArray) and isinstance(union.type, pa.DenseUnionType)
    assert assert_type(union.type.mode, Literal["dense"]) == "dense"
    assert union.to_pylist() == [2, "x", 1]
    item = assert_type(union[1], pa.UnionScalar)
    assert isinstance(item, pa.UnionScalar) and item.type_code == 9
    if TYPE_CHECKING:
        assert_type(item.value, pa.Scalar[Any] | None)
    assert isinstance(item.value, pa.StringScalar)
    assert pa.chunked_array([union[:1], union[1:]]).to_pylist() == [2, "x", 1]


def test_run_end_slice_spans_partial_runs():
    runs = pa.RunEndEncodedArray.from_arrays(
        pa.array([2, 5, 7], pa.int16()), pa.array(["one", None, "two"])
    )
    window = runs.slice(3, 3)
    if TYPE_CHECKING:
        assert_type(window, pa.RunEndEncodedArray[lib.Int16Type, lib.StringType])
    assert isinstance(window, pa.RunEndEncodedArray)
    assert assert_type(window.find_physical_offset(), int) == 1
    assert assert_type(window.find_physical_length(), int) == 2
    assert assert_type(window.to_pylist(), list[str | None]) == [None, None, "two"]


def test_dictionary_chunks_remap_indices_when_combined():
    dtype = pa.dictionary(pa.int8(), pa.string())
    chunks = pa.chunked_array([["x", "y"], ["y", None, "x"]], dtype)
    first, second = chunks.iterchunks()
    combined = chunks.combine_chunks()
    if TYPE_CHECKING:
        assert_type(first, pa.DictionaryArray[lib.Int8Type, lib.StringType])
        assert_type(chunks[2], pa.DictionaryScalar[lib.Int8Type, lib.StringType])
    assert isinstance(first, pa.DictionaryArray) and isinstance(second, pa.DictionaryArray)
    assert first.dictionary.to_pylist() == ["x", "y"]
    assert second.dictionary.to_pylist() == ["y", "x"]
    assert isinstance(chunks[2], pa.DictionaryScalar) and chunks[2].index.as_py() == 0
    assert isinstance(combined, pa.DictionaryArray) and combined.type == dtype
    assert combined.indices.to_pylist() == [0, 1, 1, None, 0]
    assert assert_type(combined.to_pylist(), list[str | None]) == ["x", "y", "y", None, "x"]


def test_chunked_slice_and_null_selection_cross_boundaries():
    values = pa.chunked_array([[1.0, None], [float("nan"), 4.0]])
    middle = values[1:3]
    missing = middle.is_null(nan_is_null=True)
    filtered = values.filter([True, False, None, True], "emit_null")
    if TYPE_CHECKING:
        assert_type(middle, pa.ChunkedArray[pa.DoubleScalar])
        assert_type(missing, pa.ChunkedArray[pa.BooleanScalar])
        assert_type(filtered, pa.ChunkedArray[pa.DoubleScalar])
    assert isinstance(middle, pa.ChunkedArray) and middle.num_chunks == 2
    assert middle.null_count == 1 and middle.is_nan().to_pylist() == [None, True]
    assert isinstance(missing, pa.ChunkedArray) and missing.to_pylist() == [True, True]
    assert isinstance(filtered, pa.ChunkedArray) and filtered.to_pylist() == [1.0, None, 4.0]


def test_schema_metadata_and_promotion():
    field = pa.field("id", pa.int16(), nullable=False, metadata={"unit": "count"})
    if TYPE_CHECKING:
        assert_type(field, pa.Field[lib.Int16Type])
    schema = assert_type(pa.schema([field], metadata={"source": "first"}), pa.Schema)
    assert isinstance(schema, pa.Schema)
    metadata = assert_type(schema.field("id").metadata, dict[bytes, bytes] | None)
    assert metadata == {b"unit": b"count"}
    other = pa.schema([("id", pa.int64()), ("label", pa.string())])
    with pytest.raises(pa.ArrowTypeError):
        pa.unify_schemas([schema, other])
    promoted = assert_type(
        pa.unify_schemas([schema, other], promote_options="permissive"), pa.Schema
    )
    assert isinstance(promoted, pa.Schema) and promoted.names == ["id", "label"]
    assert promoted.field("id").type == pa.int64() and promoted.field("id").nullable
    assert promoted.field("id").metadata == field.metadata
    assert promoted.metadata == {b"source": b"first"}
    assert not schema.field("id").nullable


def test_table_and_record_batch_struct_round_trip():
    batch = assert_type(pa.record_batch({"id": [1, 2], "name": ["a", None]}), pa.RecordBatch)
    assert isinstance(batch, pa.RecordBatch) and isinstance(batch[0], pa.Int64Array)
    rows = assert_type(batch.to_struct_array(), pa.StructArray)
    assert isinstance(rows, pa.StructArray) and rows.to_pylist() == batch.to_pylist()
    restored = assert_type(pa.RecordBatch.from_struct_array(rows), pa.RecordBatch)
    assert isinstance(restored, pa.RecordBatch) and restored.equals(batch)
    table = assert_type(pa.Table.from_batches([batch, restored]), pa.Table)
    assert isinstance(table, pa.Table) and isinstance(table["id"], pa.ChunkedArray)
    assert table["id"].num_chunks == 2
    pieces = assert_type(table.slice(1, 2).to_batches(), list[pa.RecordBatch])
    assert all(isinstance(piece, pa.RecordBatch) for piece in pieces)
    result = assert_type(pa.concat_batches(pieces), pa.RecordBatch)
    assert isinstance(result, pa.RecordBatch)
    assert result.to_pydict() == {"id": [2, 1], "name": [None, "a"]}


def test_group_aggregation_distinguishes_rows_from_valid_values():
    table = pa.table({"key": ["a", "a", "b"], "value": [3, None, None]})
    groups = assert_type(table.group_by("key", use_threads=False), pa.TableGroupBy)
    assert isinstance(groups, pa.TableGroupBy)
    result = assert_type(groups.aggregate([("value", "sum"), ([], "count_all")]), pa.Table)
    assert isinstance(result, pa.Table)
    assert result.sort_by("key").to_pydict() == {
        "key": ["a", "b"],
        "value_sum": [3, None],
        "count_all": [2, 1],
    }


def test_tensor_and_fixed_shape_array_share_numpy_storage():
    data = np.arange(12, dtype=np.int32).reshape(2, 2, 3)
    tensor = assert_type(pa.Tensor.from_numpy(data, dim_names=["batch", "x", "y"]), pa.Tensor)
    assert isinstance(tensor, pa.Tensor) and tensor.type == pa.int32()
    assert assert_type(tensor.shape, tuple[int, ...]) == (2, 2, 3)
    assert assert_type(tensor.strides, tuple[int, ...]) == data.strides
    array = assert_type(pa.FixedShapeTensorArray.from_tensor(tensor), pa.FixedShapeTensorArray)
    assert isinstance(array, pa.FixedShapeTensorArray) and array.type.shape == [2, 3]
    restored = assert_type(array.to_numpy_ndarray(), np.ndarray)
    assert isinstance(restored, np.ndarray) and np.shares_memory(data, restored)
    np.testing.assert_array_equal(restored, data)


def test_sparse_coordinates_and_dense_round_trip():
    data = np.array([[0, 3, 0], [4, 0, 0]], dtype=np.int32)
    sparse = assert_type(pa.SparseCOOTensor.from_dense_numpy(data), pa.SparseCOOTensor)
    assert isinstance(sparse, pa.SparseCOOTensor) and sparse.non_zero_length == 2
    values, coords = assert_type(sparse.to_numpy(), tuple[np.ndarray, np.ndarray])
    np.testing.assert_array_equal(coords, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(values, [[3], [4]])
    dense = assert_type(sparse.to_tensor(), pa.Tensor)
    assert isinstance(dense, pa.Tensor) and dense.type == pa.int32()
    np.testing.assert_array_equal(dense.to_numpy(), data)


def test_cpu_buffer_slices_and_array_copy():
    backing = bytearray([1, 2, 3, 4])
    buf = assert_type(pa.py_buffer(backing), pa.Buffer)
    view = assert_type(buf[1:3], pa.Buffer)
    assert isinstance(view, pa.Buffer) and view.address == buf.address + 1
    values = pa.Array.from_buffers(pa.uint8(), 2, [None, view])
    if TYPE_CHECKING:
        assert_type(values, pa.Array[pa.Scalar[lib.UInt8Type]])
    assert isinstance(values, pa.UInt8Array)
    manager = assert_type(pa.default_cpu_memory_manager(), pa.MemoryManager)
    assert isinstance(manager, pa.MemoryManager) and manager.is_cpu
    device = assert_type(manager.device, pa.Device)
    assert isinstance(device, pa.Device) and device.is_cpu
    assert assert_type(device.device_type, pa.DeviceAllocationType) == pa.DeviceAllocationType.CPU
    copied = assert_type(values.copy_to(manager), pa.UInt8Array)
    backing[1] = 9
    assert view.to_pybytes() == b"\x09\x03" and values.to_pylist() == [9, 3]
    assert isinstance(copied, pa.UInt8Array) and copied.to_pylist() == [2, 3]


def test_resizable_buffer_tracks_allocation_lifetime():
    pool = assert_type(pa.proxy_memory_pool(pa.system_memory_pool()), pa.ProxyMemoryPool)
    assert isinstance(pool, pa.ProxyMemoryPool)
    buf = assert_type(pa.allocate_buffer(64, pool, resizable=True), pa.ResizableBuffer)
    try:
        assert isinstance(buf, pa.ResizableBuffer) and buf.is_mutable
        before = assert_type(pool.bytes_allocated(), int)
        assert before >= buf.size == 64
        assert assert_type(buf.resize(256), None) is None
        assert buf.size == 256 and pool.bytes_allocated() > before
    finally:
        del buf
    assert pool.bytes_allocated() == 0


def test_string_view_builder_resets_after_finish():
    builder = lib.StringViewBuilder(pa.default_memory_pool())
    assert assert_type(builder.append_values(["α", b"beta", None]), None) is None
    assert len(builder) == 3 and assert_type(builder.null_count, int) == 1
    values = assert_type(builder.finish(), pa.StringViewArray)
    assert isinstance(values, pa.StringViewArray) and values.to_pylist() == ["α", "beta", None]
    assert len(builder) == builder.null_count == 0
    builder.append("new")
    assert builder.finish().to_pylist() == ["new"]


def test_conditional_promotion_and_date32_seconds_runtime():
    from datetime import date
    from typing import Literal

    import pyarrow.compute as pc

    i = pa.array([0, 1], pa.int8())
    u = pa.array([0, 1], pa.uint8())
    f = pa.array([1.5, 2.5], pa.float32())
    m = pa.array([True, False])
    c = pa.chunked_array([m])
    ku = pa.chunked_array([u])
    t = pa.array([date(2024, 1, 2), date(2024, 1, 1)], pa.date32())

    bool_arr = assert_type(pc.if_else(m, True, False), pa.BooleanArray)
    assert isinstance(bool_arr, pa.BooleanArray) and bool_arr.to_pylist() == [True, False]

    int_arr = assert_type(pc.if_else(m, 1, 2), pa.Int64Array)
    assert isinstance(int_arr, pa.Int64Array) and int_arr.to_pylist() == [1, 2]
    assert pc.sum(int_arr).as_py() == 3
    assert pc.divide(int_arr, 2).to_pylist() == [0, 1]
    assert pc.multiply(int_arr, 2).to_pylist() == [2, 4]

    ku_same = pc.if_else(m, ku, ku)
    if TYPE_CHECKING:
        assert_type(ku_same, pa.ChunkedArray[pa.UInt8Scalar])
    assert ku_same.type == pa.uint8()

    f_double = assert_type(pc.if_else(True, f[0], 1.5), pa.DoubleScalar)
    assert isinstance(f_double, pa.DoubleScalar) and f_double.as_py() == 1.5

    diff = t - t[1]
    if TYPE_CHECKING:
        assert_type(diff, pa.DurationArray[Literal["s"]])
    assert diff.type == pa.duration("s")
    diff_scalar = t[0] - t[1]
    if TYPE_CHECKING:
        assert_type(diff_scalar, pa.DurationScalar[Literal["s"]])
    assert diff_scalar.type == pa.duration("s")

    # Scalar-condition if_else narrowing, bool+None, and choose with None
    same_i8 = assert_type(pc.if_else(True, i, i), pa.Int8Array)
    assert isinstance(same_i8, pa.Int8Array) and same_i8.to_pylist() == [0, 1]

    mixed_iu = pc.if_else(False, i, u)
    mixed_ui = pc.if_else(False, u, i)
    if TYPE_CHECKING:
        assert_type(mixed_iu, pa.Array[pc.SignedIntegerScalar])
        assert_type(mixed_ui, pa.Array[pc.SignedIntegerScalar])
    assert isinstance(mixed_iu, pa.Int16Array) and mixed_iu.type == pa.int16()
    assert isinstance(mixed_ui, pa.Int16Array) and mixed_ui.type == pa.int16()

    none_left = assert_type(pc.if_else(True, None, i), pa.Int8Array)
    assert isinstance(none_left, pa.Int8Array) and none_left.to_pylist() == [None, None]
    none_right = assert_type(pc.if_else(True, i, None), pa.Int8Array)
    assert isinstance(none_right, pa.Int8Array) and none_right.to_pylist() == [0, 1]

    i8_py_int = assert_type(pc.if_else(True, i, 1), pa.Int64Array)
    assert isinstance(i8_py_int, pa.Int64Array) and i8_py_int.to_pylist() == [0, 1]
    py_int_i8 = assert_type(pc.if_else(True, 1, i), pa.Int64Array)
    assert isinstance(py_int_i8, pa.Int64Array) and py_int_i8.to_pylist() == [1, 1]

    bool_none_arr = assert_type(pc.if_else(m, True, None), pa.BooleanArray)
    assert isinstance(bool_none_arr, pa.BooleanArray) and bool_none_arr.to_pylist() == [True, None]
    none_bool_arr = assert_type(pc.if_else(m, None, True), pa.BooleanArray)
    assert isinstance(none_bool_arr, pa.BooleanArray) and none_bool_arr.to_pylist() == [None, True]
    bool_none_chunk = pc.if_else(c, None, True)
    if TYPE_CHECKING:
        assert_type(bool_none_chunk, pa.ChunkedArray[pa.BooleanScalar])
    assert bool_none_chunk.type == pa.bool_()
    bool_none_scalar = assert_type(pc.if_else(True, None, True), pa.BooleanScalar)
    assert isinstance(bool_none_scalar, pa.BooleanScalar) and bool_none_scalar.as_py() is None

    k = pa.chunked_array([i])
    choose_nulls = pc.choose(i, i, None)
    if TYPE_CHECKING:
        assert_type(choose_nulls, pa.Array[pa.Int8Scalar | pa.NullScalar])
    assert isinstance(choose_nulls, pa.NullArray) and choose_nulls.type == pa.null()
    assert pc.call_function("bit_wise_not", [choose_nulls]).to_pylist() == [None, None]
    choose_chunk_nulls = pc.choose(k, i, None)
    if TYPE_CHECKING:
        assert_type(choose_chunk_nulls, pa.ChunkedArray[pa.Int8Scalar | pa.NullScalar])
    assert choose_chunk_nulls.type == pa.null()
    choose_scalar_null = assert_type(pc.choose(0, i[0], None), pa.Int8Scalar | pa.NullScalar)
    assert isinstance(choose_scalar_null, pa.NullScalar) and choose_scalar_null.type == pa.null()
