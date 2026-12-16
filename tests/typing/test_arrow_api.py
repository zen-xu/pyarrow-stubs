from typing import TYPE_CHECKING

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
    assert_type(xs.cast(options=options), pa.Array)
    assert_type(xs.cast(None, None, options), pa.Array)
    assert_type(xs.cast(pa.int32(), None), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(pc.field("x").cast(None, None, options), pc.Expression)
    assert_type(pc.field("x").cast(options=options), pc.Expression)
    xs.cast(pa.string(), options=options)  # E: no-matching-overload
    pc.field("x").cast(pa.int32(), options=options)  # E: no-matching-overload


def test_from_pandas_positional():
    pool = pa.default_memory_pool()
    values = np.array([1, 2])
    assert_type(
        pa.Array.from_pandas(values, None, pa.int32(), True, pool),
        pa.Array[pa.Scalar[lib.Int32Type]],
    )
    assert_type(pa.Array.from_pandas(values, type=pa.int32()), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(pa.Array.from_pandas(values, None, None, False, pool), pa.Array[pa.Scalar])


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
    assert_type(next(pa.scalar({"a": 1}).items()), tuple[str, pa.Scalar])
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
