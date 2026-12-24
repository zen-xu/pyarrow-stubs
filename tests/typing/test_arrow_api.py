from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs

from pyarrow import lib
from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow._dataset as dataset
    import pyarrow._flight as flight
    import pyarrow.acero as ac
    import pyarrow.benchmark as benchmark


def test_cast_arguments():
    xs = pa.array([1])
    options = pc.CastOptions(pa.int32())
    assert_type(xs.cast(options=options), pa.Array[Any])
    assert_type(xs.cast(None, None, options), pa.Array[Any])
    assert_type(xs.cast(pa.int32(), None), pa.Array[pa.Int32Scalar])
    assert_type(xs.cast("int32"), pa.Array[pa.Int32Scalar])
    assert_type(xs.cast(pa.int32(), False, None, pa.default_memory_pool())[0], pa.Int32Scalar)
    xs.cast(safe=True, options=options)  # E: invalid-argument-type
    assert_type(pc.field("x").cast(None, None, options), pc.Expression)
    assert_type(pc.field("x").cast(options=options), pc.Expression)
    xs.cast(pa.string(), options=options)  # E: no-matching-overload
    pc.field("x").cast(pa.int32(), options=options)  # E: no-matching-overload


def test_cast_scalar_types():
    storage = pa.array([b"\x00" * 16], pa.binary(16))
    assert_type(storage.cast(pa.uuid()), pa.Array[pa.UuidScalar])
    uuids = storage.cast(target_type=pa.uuid(), memory_pool=pa.default_memory_pool())
    assert_type(uuids[0], pa.UuidScalar)
    chunks = pa.chunked_array([storage]).cast(pa.uuid())
    assert_type(chunks, pa.ChunkedArray[pa.UuidScalar])
    u: pa.ChunkedArray[pa.UuidScalar] = pa.chunked_array([storage]).cast(pa.uuid())
    assert_type(u[0], pa.UuidScalar)
    assert_type(next(chunks.iterchunks()), pa.UuidArray)
    assert_type(pa.array([1.0]).cast(pa.float64()), pa.Array[pa.DoubleScalar])
    doubles = pa.chunked_array([[1.0]], pa.float64())
    assert_type(doubles, pa.ChunkedArray[pa.DoubleScalar])
    assert_type(doubles.cast(target_type=pa.float64())[0], pa.DoubleScalar)
    lists = pa.array([[1]])
    assert_type(lists.cast(pa.list_(pa.int32()))[0].type.value_type, lib.Int32Type)
    nested = pa.chunked_array([lists]).cast(pa.list_(pa.int32()))
    assert_type(next(nested.iterchunks())[0].type.value_type, lib.Int32Type)


def test_ordered_array_targets():
    dictionary = pa.dictionary(pa.int8(), pa.string(), ordered=True)
    labels = pa.array(["a"], dictionary)
    assert_type(labels[0].type.ordered, Literal[True])
    assert_type(labels.cast(dictionary)[0].type.ordered, Literal[True])
    assert_type(pa.chunked_array([labels]).cast(dictionary)[0].type.ordered, Literal[True])

    mapping = pa.map_(pa.string(), pa.int32(), keys_sorted=True)
    pairs = pa.array([[("a", 1)]], mapping)
    assert_type(pairs[0].type.keys_sorted, Literal[True])
    assert_type(pairs.cast(mapping)[0].type.keys_sorted, Literal[True])
    assert_type(pa.chunked_array([pairs]).cast(mapping)[0].type.keys_sorted, Literal[True])

    assert_type(
        pa.array(["a"], pa.dictionary(pa.int8(), pa.string()))[0].type.ordered, Literal[False]
    )
    assert_type(pairs.cast(pa.map_(pa.string(), pa.int32()))[0].type.keys_sorted, Literal[False])


def test_list_union_targets():
    def check(z: pa.ListType[lib.Int32Type] | pa.ListType[lib.Float64Type]):
        a = pa.array([[1]], z)
        b = a.cast(z)
        c = pa.chunked_array([a]).cast(z)
        assert_type(a[0].type.value_type, lib.Int32Type | lib.Float64Type)
        assert_type(b[0].type.value_type, lib.Int32Type | lib.Float64Type)
        assert_type(c[0].type.value_type, lib.Int32Type | lib.Float64Type)
        _bad: lib.StringType = a[0].type.value_type  # E: invalid-assignment
        _bad = b[0].type.value_type  # E: invalid-assignment
        _bad = c[0].type.value_type  # E: invalid-assignment


def test_nested_union_targets():
    def check(
        z: pa.FixedSizeListType[lib.Int32Type, int] | pa.FixedSizeListType[lib.Float64Type, int],
    ):
        a = pa.array([[1]], z)
        b = a.cast(z)
        c = pa.chunked_array([a]).cast(z)
        assert_type(a[0].type.value_type, lib.Int32Type | lib.Float64Type)
        assert_type(b[0].type.value_type, lib.Int32Type | lib.Float64Type)
        assert_type(c[0].type.value_type, lib.Int32Type | lib.Float64Type)
        _bad: lib.StringType = a[0].type.value_type  # E: invalid-assignment
        _bad = b[0].type.value_type  # E: invalid-assignment
        _bad = c[0].type.value_type  # E: invalid-assignment


def test_time_union_targets():
    def check(z: pa.Time32Type[Literal["s"]] | pa.Time32Type[Literal["ms"]]):
        a = pa.array([1], z)
        b = a.cast(z)
        c = pa.chunked_array([a]).cast(z)
        assert_type(a[0].type.unit, Literal["s", "ms"])
        assert_type(b[0].type.unit, Literal["s", "ms"])
        assert_type(c[0].type.unit, Literal["s", "ms"])
        _bad: Literal["day"] = b[0].type.unit  # E: invalid-assignment
        _bad = c[0].type.unit  # E: invalid-assignment


def test_unspecified_target_parameters():
    def check(
        short: pa.Time32Type,
        long: pa.Time64Type,
        duration: pa.DurationType[Any],
        binary: pa.FixedSizeBinaryType[Any],
    ):
        xs = pa.array([1])
        chunks = pa.chunked_array([xs])
        _bad: lib.StringType = xs.cast(short)[0].type  # E: invalid-assignment
        _bad = chunks.cast(short)[0].type  # E: invalid-assignment
        _bad = xs.cast(long)[0].type  # E: invalid-assignment
        _bad = chunks.cast(long)[0].type  # E: invalid-assignment
        _bad = xs.cast(duration)[0].type  # E: invalid-assignment
        _bad = chunks.cast(duration)[0].type  # E: invalid-assignment
        _bad = pa.array([], binary)[0].type  # E: invalid-assignment
        _bad = xs.cast(binary)[0].type  # E: invalid-assignment
        _bad = chunks.cast(binary)[0].type  # E: invalid-assignment


def test_decimal_union_targets():
    def check(
        z: pa.Decimal128Type[Literal[5], Literal[2]] | pa.Decimal128Type[Literal[6], Literal[2]],
    ):
        a = pa.array([1], z)
        b = a.cast(z)
        c = pa.chunked_array([a]).cast(z)
        assert_type(a[0].type.precision, Literal[5, 6])
        assert_type(b[0].type.precision, Literal[5, 6])
        assert_type(c[0].type.precision, Literal[5, 6])
        _bad: Literal[99] = a[0].type.precision  # E: invalid-assignment
        _bad = b[0].type.precision  # E: invalid-assignment
        _bad = c[0].type.precision  # E: invalid-assignment


def test_union_array_targets():
    def check(x: pa.Array, dense: pa.DenseUnionType, sparse: pa.SparseUnionType):
        chunks = pa.chunked_array([x])
        assert_type(pa.array([], dense)[0].type, pa.DenseUnionType)
        assert_type(x.cast(dense)[0].type, pa.DenseUnionType)
        assert_type(chunks.cast(dense)[0].type, pa.DenseUnionType)
        assert_type(pa.array([], sparse)[0].type, pa.SparseUnionType)
        assert_type(x.cast(sparse)[0].type, pa.SparseUnionType)
        assert_type(chunks.cast(sparse)[0].type, pa.SparseUnionType)


def test_cast_fallbacks():
    def check(dtype: pa.DataType, extension: pa.ExtensionType):
        xs = pa.array([1])
        chunks = pa.chunked_array([xs])
        assert_type(xs.cast(dtype), pa.Array[pa.Scalar[pa.DataType]])
        assert_type(chunks.cast(dtype), pa.ChunkedArray[pa.Scalar[pa.DataType]])
        assert_type(pa.array([], extension)[0], pa.Scalar[pa.ExtensionType])
        assert_type(xs.cast(extension)[0], pa.Scalar[pa.ExtensionType])
        assert_type(chunks.cast(extension)[0], pa.Scalar[pa.ExtensionType])


def test_from_pandas_positional():
    pool = pa.default_memory_pool()
    values = np.array([1, 2])
    assert_type(
        pa.Array.from_pandas(values, None, pa.int32(), True, pool),
        pa.Array[pa.Scalar[lib.Int32Type]],
    )
    assert_type(pa.Array.from_pandas(values, type=pa.int32()), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(pa.Array.from_pandas(values, None, None, False, pool), pa.Array[Any])


def test_list_positional_arguments():
    pool = pa.default_memory_pool()
    offsets = pa.array([0, 2], type=pa.int32())
    large = pa.array([0, 2], type=pa.int64())
    sizes = pa.array([2, 0], type=pa.int32())
    values = pa.array([1, 2])
    lists = pa.ListArray.from_arrays(offsets, values, None, pool, None)
    assert_type(lists, pa.ListArray[pa.ListScalar[lib.Int64Type]])
    wide = pa.LargeListArray.from_arrays(large, values, pa.large_list(pa.int64()), pool)
    assert_type(wide, pa.LargeListArray[lib.Int64Type])
    assert_type(
        pa.ListViewArray.from_arrays(offsets, sizes, values, None, pool),
        pa.ListViewArray[lib.Int64Type],
    )
    view = pa.LargeListViewArray.from_arrays(large, pa.array([2, 0]), values, None, pool, None)
    assert_type(view, pa.LargeListViewArray[lib.Int64Type])
    fixed = pa.FixedSizeListArray.from_arrays(values, None, pa.list_(pa.int64(), 2), None)
    assert_type(fixed, pa.FixedSizeListArray[lib.Int64Type, int])
    assert_type(
        pa.FixedSizeListArray.from_arrays(values, type=pa.list_(pa.int64(), 2)),
        pa.FixedSizeListArray[lib.Int64Type, int],
    )
    mapping = pa.MapArray.from_arrays(offsets, pa.array(["a", "b"]), values, None, pool, None)
    assert_type(mapping, pa.MapArray[lib.StringType, lib.Int64Type])


def test_tensor_data_types():
    data = np.arange(4).reshape(2, 2)
    assert_type(pa.Tensor.from_numpy(data).type, pa.DataType)
    assert_type(pa.SparseCOOTensor.from_dense_numpy(data).type, pa.DataType)
    assert_type(pa.SparseCSRMatrix.from_dense_numpy(data).type, pa.DataType)
    assert_type(pa.SparseCSCMatrix.from_dense_numpy(data).type, pa.DataType)
    assert_type(pa.SparseCSFTensor.from_dense_numpy(data).type, pa.DataType)
    csf = pa.SparseCSFTensor.from_numpy(data, data, data, (2, 2), [0, 1], ["x", "y"])
    assert_type(csf, pa.SparseCSFTensor)
    pa.SparseCSFTensor.from_numpy(
        data,
        data,
        data,
        (2, 2),
        axis_order="xy",  # E: invalid-argument-type
    )
    scalar = pa.scalar([1, 2], type=pa.fixed_shape_tensor(pa.int64(), [2]))
    assert_type(scalar, pa.FixedShapeTensorScalar)
    assert_type(scalar.to_tensor(), pa.Tensor)


def test_metadata_and_values():
    assert_type(pa.string_view().has_variadic_buffers, bool)
    metadata = pa.KeyValueMetadata({"a": "b"})
    assert_type(metadata.key(0), bytes)
    assert_type(metadata.value(0), bytes)
    metadata.key("a")  # E: invalid-argument-type
    assert_type(next(pa.scalar({"a": 1}).items()), tuple[str, pa.Scalar[Any]])
    assert_type(pa.types.is_boolean_value(True), bool)
    assert_type(pa.types.is_integer_value(1), bool)
    assert_type(pa.types.is_float_value(1.25), bool)
    assert_type(benchmark.benchmark_PandasObjectIsNull(obj=[1]), None)
    benchmark.benchmark_PandasObjectIsNull(obj=1)  # E: invalid-argument-type


def test_dataset_scan_and_write():
    batch = pa.record_batch({"a": [1]})
    assert_type(pa.concat_batches([batch, batch]), pa.RecordBatch)
    source = ds.dataset(pa.table({"a": [1]}))
    assert_type(ac.ScanNodeOptions(source, columns=["a"]), ac.ScanNodeOptions)
    options = ds.ParquetFileFormat().make_write_options()
    dataset._filesystemdataset_write(
        source.scanner(),
        "dir",
        "part-{i}",
        fs.LocalFileSystem(),
        ds.DirectoryPartitioning(batch.schema),
        True,
        options,
        100,
        None,
        "error",
        10,
        100,
        1,
        50,
        True,
    )


def test_python_visible_members():
    def check(
        reader: lib._RecordBatchFileReader,
        writer: lib._RecordBatchStreamWriter,
        middleware: flight._ServerMiddlewareWrapper,
        tabular: lib._Tabular,
    ):
        assert_type(reader.__exit__(exc_type=None, exc_value=None, traceback=None), None)
        writer.__dealloc__()  # E: missing-attribute
        middleware.send_headers()  # E: missing-attribute
        tabular.nbytes  # E: missing-attribute

    lib.SignalStopHandler().__dealloc__()  # E: missing-attribute
    assert_type(pa.record_batch({"a": [1]}).nbytes, int)
    assert_type(pa.table({"a": [1]}).nbytes, int)
