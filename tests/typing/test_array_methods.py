from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa

from pyarrow import lib
from typing_extensions import assert_type


if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


def test_array_core_methods_and_properties():
    arr = pa.array([1, None, 3])
    assert_type(arr.type, lib.Int64Type)
    assert_type(len(arr), int)
    assert_type(arr.null_count, int)
    assert_type(arr.offset, int)
    assert_type(arr.nbytes, int)
    assert_type(arr.get_total_buffer_size(), int)
    assert_type(arr.__sizeof__(), int)
    assert_type(arr.is_cpu, bool)
    assert_type(arr.device_type, pa.DeviceAllocationType)
    assert_type(arr.buffers(), list[pa.Buffer | None])
    assert_type(arr.diff(pa.array([1, 2, 3])), str)
    assert_type(arr.equals(pa.array([1, None, 3])), bool)
    assert_type(arr.to_string(indent=2, window=5, skip_new_lines=True, element_size_limit=50), str)
    assert_type(arr.validate(full=True), None)
    assert_type(arr[0], pa.Int64Scalar)
    assert_type(arr[1:], pa.Int64Array)
    assert_type(arr.slice(1, 2), pa.Int64Array)
    assert_type(next(iter(arr)), pa.Int64Scalar)
    assert_type(arr.sum(), pa.Int64Scalar)
    assert_type(pa.array([True, False]).sum(), pa.UInt64Scalar)
    assert_type(pa.array([1.5, 2.5]).sum(), pa.DoubleScalar)
    assert_type(arr.unique(), pa.Int64Array)
    assert_type(arr.value_counts(), pa.StructArray)
    assert_type(arr.dictionary_encode("encode"), pa.DictionaryArray)
    assert_type(arr.is_null(nan_is_null=False), pa.BooleanArray)
    assert_type(arr.is_nan(), pa.BooleanArray)
    assert_type(arr.is_valid(), pa.BooleanArray)
    assert_type(arr.fill_null(0), pa.Array[pa.Scalar[lib._BasicDataType[int]]])
    assert_type(arr.drop_null(), pa.Int64Array)
    assert_type(arr.take([2, 0]), pa.Int64Array)
    assert_type(
        arr.filter([True, False, True], null_selection_behavior="emit_null"), pa.Int64Array
    )
    assert_type(arr.index(3, start=0, end=3), pa.Int64Scalar)
    assert_type(arr.index(pa.scalar(3)), pa.Int64Scalar)
    assert_type(arr.sort("descending", null_placement="at_start"), pa.Int64Array)
    assert_type(arr.cast(pa.int32(), safe=False), pa.Array[pa.Int32Scalar])
    assert_type(arr.view(pa.uint64()), pa.Array[pa.Scalar[lib.UInt64Type]])
    assert_type(arr.to_pylist(), list[int | None])
    assert_type(arr.to_numpy(zero_copy_only=False), np.ndarray)
    assert_type(arr.__array__(dtype=np.dtype("float64"), copy=True), np.ndarray)
    assert_type(arr.to_pandas(integer_object_nulls=True), pd.Series)
    assert_type(arr.to_tensor(allow_nulls=True), pa.Tensor)
    assert_type(pa.Array.from_dlpack(arr, copy=False), pa.Array[Any])
    assert_type(arr.__dlpack__(max_version=(1, 0), copy=False), Any)
    assert_type(arr.__dlpack_device__(), tuple[int, int])
    assert_type(abs(arr), pa.Int64Array)
    assert_type(-arr, pa.Int64Array)
    assert_type(
        arr + 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr + arr,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr + pa.chunked_array([[1, 2, 3]]),
        pa.ChunkedArray[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr - 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr * 2,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr / 2,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr**2,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr & 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr | 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr ^ 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr << 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(
        arr >> 1,
        pa.Array[pa.Int8Scalar | pa.Int16Scalar | pa.Int32Scalar | pa.Int64Scalar],
    )
    assert_type(arr.copy_to(pa.default_cpu_memory_manager()), pa.Int64Array)
    stats = arr.statistics
    assert_type(stats, lib.ArrayStatistics | None)
    if stats is not None:
        assert_type(stats.null_count, int)
        assert_type(stats.distinct_count, int)
        assert_type(stats.is_min_exact, bool)
        assert_type(stats.is_max_exact, bool)
        assert_type(stats.is_null_count_exact, bool)
        assert_type(stats.is_distinct_count_exact, bool)
    assert_type(pa.concat_arrays([arr, arr]), pa.Int64Array)
    assert_type(pa.arange(0, 10, 2), pa.Int64Array)
    assert_type(pa.arange(0, 5, memory_pool=pa.default_memory_pool()), pa.Int64Array)
    arr.equals(pa.array(["a"]))  # E: invalid-argument-type
    arr.filter([True], null_selection_behavior="keep")  # E: invalid-argument-type
    arr.sort("reverse")  # E: invalid-argument-type
    arr.validate(True)  # E: too-many-positional-arguments


def test_array_factories_nulls_and_from_buffers():
    assert_type(pa.nulls(3), pa.NullArray)
    assert_type(pa.nulls(3, pa.int32()), pa.Int32Array)
    assert_type(pa.nulls(3, pa.string()), pa.StringArray)
    assert_type(pa.nulls(3, pa.timestamp("ms", "UTC")), pa.TimestampArray[Literal["ms"], str])
    assert_type(pa.nulls(3, pa.list_(pa.int16())), pa.ListArray[pa.ListScalar[lib.Int16Type]])
    assert_type(pa.nulls(3, pa.large_list(pa.int16())), pa.LargeListArray[lib.Int16Type])
    assert_type(pa.nulls(3, pa.struct([("a", pa.int8())])), pa.StructArray)
    assert_type(
        pa.nulls(3, pa.dictionary(pa.int8(), pa.string())),
        pa.DictionaryArray[lib.Int8Type, lib.StringType],
    )
    assert_type(pa.nulls(3, pa.bool8()), pa.Bool8Array)
    assert_type(pa.nulls(3, pa.uuid()), pa.UuidArray[Any])
    assert_type(pa.nulls(3, pa.json_()), pa.JsonArray[Any])
    buf = pa.py_buffer(b"\x01\x00\x00\x00")
    assert_type(
        pa.Array.from_buffers(pa.int32(), 1, [None, buf]), pa.Array[pa.Scalar[lib.Int32Type]]
    )
    assert_type(pa.StringArray.from_buffers(1, buf, buf), pa.StringArray)
    assert_type(pa.LargeStringArray.from_buffers(1, buf, buf), pa.LargeStringArray)
    assert_type(
        pa.Array.from_pandas(pd.Series([1, 2]), type=pa.int32()),
        pa.Array[pa.Scalar[lib.Int32Type]],
    )
    assert_type(pa.Array.from_pandas(pd.Series([1, 2])), pa.Array[Any])
    pa.nulls("3")  # E: invalid-argument-type


def test_nested_and_encoded_array_subclasses():
    offsets = pa.array([0, 2, 3], pa.int32())
    vals = pa.array([10, 20, 30], pa.int32())
    lists = pa.ListArray.from_arrays(offsets, vals)
    assert_type(lists, pa.ListArray[pa.ListScalar[lib.Int32Type]])
    assert_type(lists.offsets, pa.Int32Array)
    assert_type(lists.values, pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(lists.value_lengths(), pa.Int32Array)
    assert_type(lists.value_parent_indices(), pa.Int64Array)
    assert_type(lists.flatten(), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(
        pa.ListArray.from_arrays([0, 2], ["a", "b"]), pa.ListArray[pa.ListScalar[lib.StringType]]
    )

    fixed = pa.FixedSizeListArray.from_arrays(vals, 1)
    assert_type(fixed, pa.FixedSizeListArray[lib.Int32Type, int])

    keys = pa.array(["a", "b", "c"])
    maps = pa.MapArray.from_arrays(offsets, keys, vals)
    assert_type(maps, pa.MapArray[lib.StringType, lib.Int32Type])
    assert_type(maps.keys, pa.Array[pa.Scalar[lib.StringType]])
    assert_type(maps.items, pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(maps.values, pa.StructArray)
    map_base: pa.ListArray[pa.MapScalar[lib.StringType, lib.Int32Type]] = maps
    assert_type(map_base.values, pa.StructArray)

    structs = pa.StructArray.from_arrays([keys, vals], names=["k", "v"])
    assert_type(structs, pa.StructArray)
    assert_type(structs.field("k"), pa.Array[Any])
    assert_type(structs.field(1), pa.Array[Any])
    assert_type(structs.flatten(), list[pa.Array[Any]])
    assert_type(structs.sort("descending", by="k", null_placement="at_start"), pa.StructArray)

    type_codes = pa.array([0, 1], pa.int8())
    union_sparse = pa.UnionArray.from_sparse(type_codes, [pa.array([1, 2]), pa.array(["a", "b"])])
    assert_type(union_sparse, pa.UnionArray)
    assert_type(union_sparse.type_codes, pa.Int8Array)
    assert_type(union_sparse.offsets, pa.Int32Array)
    assert_type(union_sparse.field(0), pa.Array[Any])
    union_dense = pa.UnionArray.from_dense(
        type_codes, pa.array([0, 0], pa.int32()), [pa.array([1]), pa.array(["a"])]
    )
    assert_type(union_dense, pa.UnionArray)

    darr = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0], pa.int8()), pa.array(["x", "y"]))
    assert_type(darr, pa.DictionaryArray)
    assert_type(darr.dictionary_encode(), pa.DictionaryArray)

    ree = pa.RunEndEncodedArray.from_arrays(pa.array([2, 5], pa.int32()), pa.array(["a", "b"]))
    assert_type(ree, pa.RunEndEncodedArray[lib.Int32Type, lib.StringType])
    assert_type(ree.run_ends, pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(ree.values, pa.Array[pa.Scalar[lib.StringType]])
    assert_type(ree.find_physical_offset(), int)
    assert_type(ree.find_physical_length(), int)


def test_extension_array_subclasses():
    opaque_type = pa.opaque(pa.int32(), "tag", "vendor")
    ext = pa.ExtensionArray.from_storage(opaque_type, pa.array([1, 2], pa.int32()))
    assert_type(ext, pa.ExtensionArray[pa.Int32Array])
    assert_type(ext.storage, pa.Int32Array)

    tensor_arr = pa.FixedShapeTensorArray.from_numpy_ndarray(
        np.zeros((2, 3), dtype=np.float32), dim_names=["rows", "cols"]
    )
    assert_type(tensor_arr, pa.FixedShapeTensorArray)
    assert_type(tensor_arr.to_numpy_ndarray(), np.ndarray)
    tensor_val = tensor_arr.to_tensor()
    assert_type(tensor_val, pa.Tensor)
    assert_type(pa.FixedShapeTensorArray.from_tensor(tensor_val), pa.FixedShapeTensorArray)
    assert_type(
        pa.FixedShapeTensorArray.from_dlpack(tensor_arr, copy=False), pa.FixedShapeTensorArray
    )
    assert_type(tensor_arr.__dlpack__(max_version=(1, 0), copy=False), Any)

    b8 = pa.Bool8Array.from_storage(pa.array([0, 1], pa.int8()))
    assert_type(b8, pa.Bool8Array)
    assert_type(pa.Bool8Array.from_numpy(np.array([True, False])), pa.Bool8Array)
    assert_type(b8.to_numpy(), np.ndarray)
    pa.Bool8Array.from_storage(pa.array([0, 1], pa.int32()))  # E: invalid-argument-type

    int_arr: pa.IntegerArray[pa.Int64Scalar] = pa.array([1, 2])
    float_arr: pa.FloatingPointArray[pa.DoubleScalar] = pa.array([1.0, 2.0])
    list_arr: lib.BaseListArray[pa.ListScalar[lib.Int32Type]] = pa.ListArray.from_arrays(
        [0, 1], pa.array([1], pa.int32())
    )
    assert_type(int_arr[0], pa.Int64Scalar)
    assert_type(float_arr[0], pa.DoubleScalar)
    assert_type(list_arr.value_lengths(), pa.Int32Array)
