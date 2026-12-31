from typing import TYPE_CHECKING, Any, Protocol

import pyarrow as pa

from typing_extensions import CapsuleType, assert_type


if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.lib as lib

    from pyarrow.interchange.dataframe import _PyArrowDataFrame


def test_table_factories():
    schema = pa.schema([("id", pa.int64()), ("name", pa.string())])
    ids = pa.array([1, 2])
    names = pa.chunked_array([["a"], ["b"]])
    assert_type(pa.table({"id": ids, "name": names}, schema), pa.Table)
    assert_type(pa.table([ids, pa.array(["a", "b"])], schema), pa.Table)
    assert_type(pa.table([ids, names], names=["id", "name"], metadata={b"v": b"1"}), pa.Table)
    assert_type(pa.Table.from_arrays([ids, names], schema=schema), pa.Table)
    assert_type(pa.Table.from_arrays([ids], names=["id"], metadata={"v": "1"}), pa.Table)
    assert_type(pa.Table.from_pydict({"id": np.arange(2), "name": names}, schema), pa.Table)
    rows = [{"id": 1, "name": "a"}, {"id": 2, "name": None}]
    assert_type(pa.Table.from_pylist(rows, schema=schema), pa.Table)
    assert_type(pa.Table.from_pylist(rows, metadata={"v": b"1"}), pa.Table)
    pa.table({"id": ids}, names=["other"])  # E: no-matching-overload
    pa.table({"id": 1})  # E: no-matching-overload
    pa.table([ids, names], schema, schema=schema)  # E: no-matching-overload
    pa.table([ids, names], schema, metadata={"v": "1"})  # E: no-matching-overload
    pa.Table.from_pydict({"id": 1})  # E: invalid-argument-type
    pa.Table.from_pylist([1, 2])  # E: invalid-argument-type
    pa.Table.from_arrays([ids], names=[1])  # E: invalid-argument-type


def test_table_columns_and_metadata():
    table = pa.table({"id": [1, 2], "name": ["a", "b"]})
    assert_type(table.schema, pa.Schema)
    assert_type(table.shape, tuple[int, int])
    assert_type(table.num_rows, int)
    assert_type(len(table), int)
    assert_type(table.num_columns, int)
    assert_type(table.column_names, list[str])
    assert_type(table.nbytes, int)
    assert_type(table.get_total_buffer_size(), int)
    assert_type(table.__sizeof__(), int)
    assert_type(table.is_cpu, bool)
    assert_type(table.validate(full=True), None)
    assert_type(table["id"], pa.ChunkedArray[Any])
    assert_type(table[1], pa.ChunkedArray[Any])
    assert_type(table.column("name"), pa.ChunkedArray[Any])
    assert_type(table.column(0), pa.ChunkedArray[Any])
    assert_type(table.columns, list[pa.ChunkedArray[Any]])
    assert_type(next(table.itercolumns()), pa.ChunkedArray[Any])
    assert_type(table.field(0), pa.Field[pa.DataType])
    assert_type(table.field("name"), pa.Field[pa.DataType])
    assert_type(table.to_string(show_metadata=True, preview_cols=1), str)
    tagged = table.replace_schema_metadata({b"source": "csv"})
    assert_type(tagged, pa.Table)
    assert_type(tagged.equals(table, check_metadata=True), bool)
    assert_type(tagged.replace_schema_metadata(), pa.Table)
    table[1.5]  # E: invalid-argument-type
    table.column([0])  # E: invalid-argument-type
    table.replace_schema_metadata({"source": 1})  # E: invalid-argument-type
    table.equals(pa.record_batch({"id": [1]}))  # E: invalid-argument-type


def test_table_row_selection_and_sorting():
    table = pa.table({"id": [2, 1, 3], "name": ["a", None, "c"]})
    assert_type(table[1:3], pa.Table)
    assert_type(table.slice(offset=1, length=2), pa.Table)
    assert_type(table.take([2, 0]), pa.Table)
    assert_type(table.take(np.array([1, 0], dtype=np.int32)), pa.Table)
    assert_type(table.filter([True, False, None], null_selection_behavior="emit_null"), pa.Table)
    assert_type(table.filter(pc.field("id") > 1), pa.Table)
    assert_type(table.filter(pa.chunked_array([[True, False], [True]])), pa.Table)
    assert_type(table.drop_null(), pa.Table)
    assert_type(table.sort_by("id"), pa.Table)
    assert_type(table.sort_by([("id", "ascending"), ("name", "descending")]), pa.Table)
    table.take(["id"])  # E: invalid-argument-type
    table.filter([1, 0])  # E: invalid-argument-type
    table.filter([True], "keep")  # E: invalid-argument-type
    table.sort_by([("id", "reverse")])  # E: invalid-argument-type


def test_table_column_transforms():
    table = pa.table({"id": [1, 2], "name": ["a", "b"]})
    count = pa.field("count", pa.int64())
    assert_type(table.add_column(1, count, pa.chunked_array([[3], [4]])), pa.Table)
    assert_type(table.append_column("score", pa.array([0.1, 0.2])), pa.Table)
    assert_type(table.set_column(0, "id", [[3], [4]]), pa.Table)
    assert_type(table.remove_column(0), pa.Table)
    assert_type(table.select([1, 0]), pa.Table)
    assert_type(table.select(name for name in ["id"]), pa.Table)
    assert_type(table.select(np.array(["name"], dtype=np.str_)), pa.Table)
    assert_type(table.rename_columns(["key", "value"]), pa.Table)
    assert_type(table.rename_columns({"name": "label"}), pa.Table)
    assert_type(table.drop_columns(["id"]), pa.Table)
    assert_type(table.drop("name"), pa.Table)
    target = pa.schema([("id", pa.int32()), ("name", pa.large_string())])
    assert_type(table.cast(target, safe=False), pa.Table)
    table.cast(pa.int32())  # E: invalid-argument-type
    table.remove_column("id")  # E: invalid-argument-type
    table.rename_columns({0: "key"})  # E: no-matching-overload
    table.drop_columns([0])  # E: invalid-argument-type
    table.select([None])  # E: invalid-argument-type


def test_table_batch_and_struct_round_trips():
    part = pa.record_batch({"id": [1, 2]})
    table = pa.Table.from_batches(iter([part, part]), schema=part.schema)
    assert_type(table, pa.Table)
    assert_type(pa.table(part), pa.Table)
    assert_type(table.to_batches(max_chunksize=1), list[pa.RecordBatch])
    reader = table.to_reader(max_chunksize=2)
    assert_type(reader, pa.RecordBatchReader)
    assert_type(pa.table(reader), pa.Table)
    assert_type(table.__arrow_c_stream__(), CapsuleType)
    rows = table.to_struct_array(max_chunksize=1)
    assert_type(rows, pa.ChunkedArray[pa.StructScalar])
    assert_type(pa.Table.from_struct_array(rows), pa.Table)
    assert_type(pa.Table.from_struct_array(part.to_struct_array()), pa.Table)
    pool = pa.default_memory_pool()
    nested = pa.table({"row": rows})
    assert_type(nested.flatten(memory_pool=pool), pa.Table)
    assert_type(table.combine_chunks(memory_pool=pool), pa.Table)
    assert_type(table.unify_dictionaries(memory_pool=pool), pa.Table)
    assert_type(pa.concat_tables([table, table], pool, promote_options="default"), pa.Table)
    assert_type(pa.concat_tables(iter([table]), promote_options="permissive"), pa.Table)
    pa.Table.from_batches([table])  # E: invalid-argument-type
    pa.Table.from_struct_array(pa.array([1]))  # E: invalid-argument-type
    pa.concat_tables([part])  # E: invalid-argument-type
    pa.concat_tables([table], promote_options="merge")  # E: invalid-argument-type


def test_table_dataframe_and_python_conversions():
    df = pd.DataFrame({"id": [1, 2]})
    schema = pa.schema([("id", pa.int64())])
    assert_type(pa.table(df, schema), pa.Table)
    assert_type(pa.table(df, nthreads=2), pa.Table)
    table = pa.Table.from_pandas(df, preserve_index=False, nthreads=1, columns=["id"], safe=True)
    assert_type(table, pa.Table)
    assert_type(table.to_pandas(ignore_metadata=True), pd.DataFrame)
    assert_type(table.to_pylist(maps_as_pydicts="lossy"), list[dict[str, Any]])
    assert_type(table.to_pydict(maps_as_pydicts="strict"), dict[str, list[Any]])
    assert_type(table.__dataframe__(allow_copy=False), _PyArrowDataFrame)
    assert_type(table.__array__(dtype=np.dtype("float64"), copy=True), np.ndarray)
    assert_type(table.to_tensor(null_to_nan=True, row_major=False), pa.Tensor)
    table.to_pydict(maps_as_pydicts="pairs")  # E: invalid-argument-type
    table.to_pylist(maps_as_pydicts=True)  # E: invalid-argument-type


def test_table_to_pandas_blocks():
    table = pa.table({"id": [1, 2]})
    options: dict[str, object] = {
        "pool": pa.default_memory_pool(),
        "strings_to_categorical": False,
        "zero_copy_only": False,
        "integer_object_nulls": False,
        "date_as_object": True,
        "timestamp_as_object": False,
        "use_threads": False,
        "deduplicate_objects": True,
        "safe": True,
        "split_blocks": True,
        "self_destruct": False,
        "coerce_temporal_nanoseconds": False,
        "maps_as_pydicts": None,
    }
    blocks = lib.table_to_blocks(options, table, categories=None, extension_columns=[])
    assert_type(blocks, list[dict[str, object]])
    lib.table_to_blocks(options, table, [1], None)  # E: invalid-argument-type


def test_table_grouped_aggregates():
    table = pa.table({"group": ["a", "a", "b"], "value": [1, None, 3]})
    groups = table.group_by("group", use_threads=False)
    assert_type(groups, pa.TableGroupBy)
    assert_type(groups.keys, list[str])
    assert_type(groups.aggregate([]), pa.Table)
    assert_type(groups.aggregate([("value", "sum"), ([], "count_all")]), pa.Table)
    summary = groups.aggregate(
        [
            ("value", "hash_count", pc.CountOptions(mode="all")),
            (["value"], "mean", pc.ScalarAggregateOptions(skip_nulls=False)),
            (("value",), "variance", pc.VarianceOptions(ddof=1)),
            ("value", "tdigest", pc.TDigestOptions(q=[0.5, 0.9])),
            ((), "hash_count_all", None),
        ]
    )
    assert_type(summary, pa.Table)
    direct = pa.TableGroupBy(table, keys=["group"], use_threads=False)
    assert_type(direct.aggregate([("value", "first_last")]), pa.Table)
    assert_type(table.group_by([]).aggregate([("value", "max")]), pa.Table)
    table.group_by([0])  # E: invalid-argument-type
    groups.aggregate([("value", "average")])  # E: invalid-argument-type
    groups.aggregate([("value", "count", "all")])  # E: invalid-argument-type
    groups.aggregate([(1, "sum")])  # E: invalid-argument-type


def test_table_joins():
    left = pa.table({"id": [1, 2], "time": [3, 4]})
    right = pa.table({"key": [1, 2], "when": [2, 3]})
    assert_type(left.join(left, keys="id", join_type="inner", right_suffix="_r"), pa.Table)
    joined = left.join(
        right,
        keys=["id"],
        right_keys=["key"],
        join_type="full outer",
        left_suffix="_left",
        right_suffix="_right",
        coalesce_keys=False,
        use_threads=False,
        filter_expression=pc.field("id") > 0,
    )
    assert_type(joined, pa.Table)
    asof = left.join_asof(right, "time", "id", tolerance=-2, right_on="when", right_by=["key"])
    assert_type(asof, pa.Table)
    left.join(right, "id", join_type="cross")  # E: invalid-argument-type
    left.join(right, keys=[0])  # E: invalid-argument-type
    left.join_asof(right, "time", ["id"], tolerance="1s")  # E: invalid-argument-type


def test_table_arrow_c_stream_protocol():
    class ArrowStreamExportable(Protocol):
        def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

    def consume(data: ArrowStreamExportable) -> None: ...

    consume(pa.table({"a": [1]}))
