from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.lib as lib
import pyarrow.pandas_compat as pc_compat

from pandas.core.dtypes.base import ExtensionDtype
from typing_extensions import assert_type


def test_pandas_compat_functions():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    series: pd.Series[Any] = pd.Series([1, 2])
    table = pa.table({"a": [1, 2], "b": ["x", "y"]})
    schema = table.schema

    assert_type(pc_compat.get_logical_type_map(), dict[int, str])
    assert_type(pc_compat.get_logical_type(pa.int64()), str)
    assert_type(pc_compat.get_numpy_logical_type_map(), dict[type[np.generic], str])
    assert_type(pc_compat.get_logical_type_from_numpy(series), str)
    assert_type(pc_compat.get_extension_dtype_info(series), tuple[str, dict[str, Any]])
    assert_type(
        pc_compat.get_column_metadata(series, "a", pa.int64(), "a"),
        pc_compat._ColumnMetadata,
    )
    assert_type(
        pc_compat.construct_metadata([series], df, ["a"], [], [], False, [pa.int64()]),
        dict[bytes, bytes],
    )
    assert_type(
        pc_compat.dataframe_to_types(df, preserve_index=False, columns=["a"]),
        tuple[list[str], list[pa.DataType], dict[bytes, bytes]],
    )
    assert_type(
        pc_compat.dataframe_to_arrays(df, schema, preserve_index=False, nthreads=1, safe=True),
        tuple[pa.Array, pa.Schema, int],
    )
    assert_type(
        pc_compat.get_datetimetz_type(series, None, pa.timestamp("ns", "UTC")),
        tuple[pd.Series, pa.DataType],
    )
    assert_type(pc_compat.make_datetimetz("ns", "UTC"), pd.DatetimeTZDtype)
    assert_type(pc_compat.table_to_dataframe({}, table, ignore_metadata=True), pd.DataFrame)
    assert_type(pc_compat.make_tz_aware(series, "UTC"), pd.Series)
    pc_compat.get_logical_type("int64")  # E: invalid-argument-type
    pc_compat.make_datetimetz(1, "UTC")  # E: invalid-argument-type


def test_pandas_api_shim():
    shim = lib._pandas_api
    assert_type(shim.have_pandas, bool)
    assert_type(shim.has_sparse, bool)
    assert_type(shim.version, str)
    assert_type(shim.is_v1(), bool)
    assert_type(shim.is_ge_v21(), bool)
    assert_type(shim.is_ge_v23(), bool)
    assert_type(shim.is_ge_v3(), bool)
    assert_type(shim.categorical_type, type[pd.Categorical])
    assert_type(shim.datetimetz_type, type[pd.DatetimeTZDtype])
    assert_type(shim.extension_dtype, type[ExtensionDtype])
    assert_type(shim.series([1, 2]), pd.Series)
    assert_type(shim.data_frame({"a": [1]}), pd.DataFrame)
    obj: Any = object()
    if shim.is_data_frame(obj):
        assert_type(obj, pd.DataFrame)
    if shim.is_series(obj):
        assert_type(obj, pd.Series)
    if shim.is_index(obj):
        assert_type(obj, pd.Index)
    if shim.is_categorical(obj):
        assert_type(obj, pd.Categorical)
    if shim.is_datetimetz(obj):
        assert_type(obj, pd.DatetimeTZDtype)
    if shim.is_extension_array_dtype(obj):
        assert_type(obj, ExtensionDtype)
