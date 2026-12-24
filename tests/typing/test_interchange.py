from collections.abc import Iterable
from typing import Any, Literal

import pyarrow as pa

from pyarrow.interchange import from_dataframe
from pyarrow.interchange.buffer import DlpackDeviceType, _PyArrowBuffer
from pyarrow.interchange.column import (
    CategoricalDescription,
    ColumnBuffers,
    ColumnNullType,
    DtypeKind,
    Endianness,
    NoBufferPresent,
    _PyArrowColumn,
)
from pyarrow.interchange.dataframe import _PyArrowDataFrame
from pyarrow.interchange.from_dataframe import (
    DataFrameObject,
    bool_column_to_array,
    buffers_to_array,
    categorical_column_to_dictionary,
    column_to_array,
    map_date_type,
    parse_datetime_format_str,
    protocol_df_chunk_to_pyarrow,
    validity_buffer_from_mask,
    validity_buffer_nan_sentinel,
)
from typing_extensions import assert_type


def test_interchange_dataframe_and_column():
    table = pa.table({"id": [1, 2], "name": ["a", "b"]})
    ix_df = _PyArrowDataFrame(table, nan_as_null=False, allow_copy=True)
    assert_type(ix_df.__dataframe__(), _PyArrowDataFrame)
    assert_type(ix_df.metadata, dict[str, Any])
    assert_type(ix_df.num_columns(), int)
    assert_type(ix_df.num_rows(), int)
    assert_type(ix_df.num_chunks(), int)
    assert_type(ix_df.column_names(), Iterable[str])
    assert_type(ix_df.select_columns([0]), _PyArrowDataFrame)
    assert_type(ix_df.select_columns_by_name(["id"]), _PyArrowDataFrame)
    assert_type(ix_df.get_chunks(2), Iterable[_PyArrowDataFrame])

    col = ix_df.get_column(0)
    assert_type(col, _PyArrowColumn)
    assert_type(ix_df.get_column_by_name("name"), _PyArrowColumn)
    assert_type(ix_df.get_columns(), Iterable[_PyArrowColumn])
    assert_type(col.size(), int)
    assert_type(col.offset, int)
    assert_type(col.dtype, tuple[DtypeKind, int, str, str])
    assert_type(col.describe_categorical, CategoricalDescription)
    assert_type(col.describe_null, tuple[ColumnNullType, Any])
    assert_type(col.null_count, int)
    assert_type(col.metadata, dict[str, Any])
    assert_type(col.num_chunks(), int)
    assert_type(col.get_chunks(), Iterable[_PyArrowColumn])

    buffers = col.get_buffers()
    assert_type(buffers, ColumnBuffers)
    buf, dtype = buffers["data"]
    assert_type(buf, _PyArrowBuffer)
    assert_type(buf.bufsize, int)
    assert_type(buf.ptr, int)
    assert_type(buf.__dlpack_device__(), tuple[DlpackDeviceType, int | None])
    assert_type(dtype, tuple[DtypeKind, int, str, str])
    ix_df.get_column("id")  # E: invalid-argument-type
    ix_df.get_column_by_name(0)  # E: invalid-argument-type


def test_interchange_from_dataframe():
    src = pa.table({"a": [1, 2], "b": ["x", "y"]})
    table = from_dataframe(src, allow_copy=True)
    assert_type(table, pa.Table)
    assert_type(protocol_df_chunk_to_pyarrow(table, allow_copy=False), pa.RecordBatch)

    col = _PyArrowColumn(pa.array([1, 2]))
    assert_type(column_to_array(col), pa.Array[Any])
    assert_type(bool_column_to_array(col), pa.Array)
    assert_type(categorical_column_to_dictionary(col), pa.DictionaryArray)
    assert_type(parse_datetime_format_str("tsn:UTC"), tuple[str, str])
    dtype = col.dtype
    assert_type(map_date_type(dtype), pa.DataType)
    assert_type(
        buffers_to_array(col.get_buffers(), dtype, 2, ColumnNullType.USE_BITMASK),
        pa.Array,
    )
    raw = pa.py_buffer(b"\x03")
    assert_type(validity_buffer_from_mask(raw, dtype, ColumnNullType.USE_BITMASK, 2), pa.Buffer)
    assert_type(validity_buffer_nan_sentinel(raw, dtype, ColumnNullType.USE_NAN, 2), pa.Buffer)
    df_proto: DataFrameObject = src
    assert_type(from_dataframe(df_proto), pa.Table)
    assert_type(Endianness.LITTLE.value, Literal["<"])
    err = NoBufferPresent("missing")
    assert_type(err, NoBufferPresent)
    from_dataframe([1, 2])  # E: invalid-argument-type
    parse_datetime_format_str(123)  # E: invalid-argument-type
