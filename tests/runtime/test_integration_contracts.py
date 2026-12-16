from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.acero as ac
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.flight as fl
import pyarrow.fs as fs
import pyarrow.substrait as sub
import pytest

from pyarrow.interchange import from_dataframe
from pyarrow.interchange.column import ColumnBuffers, _PyArrowColumn
from pyarrow.interchange.dataframe import _PyArrowDataFrame
from typing_extensions import assert_type


def test_hive_partition_pruning_and_projected_batches(tmp_path: Path):
    table = pa.table({"region": ["north", "south", "north"], "amount": [3, 5, 7]})
    schema = pa.schema([("region", pa.string())])
    hive = assert_type(ds.partitioning(schema, flavor="hive"), ds.HivePartitioning)
    assert isinstance(hive, ds.HivePartitioning)
    ds.write_dataset(table, tmp_path, format="ipc", partitioning=hive, use_threads=False)
    data = assert_type(ds.dataset(tmp_path, format="ipc", partitioning=hive), ds.FileSystemDataset)
    assert isinstance(data, ds.FileSystemDataset)
    north = ds.field("region") == "north"
    (fragment,) = data.get_fragments(filter=north)
    assert fragment.physical_schema.names == ["amount"]
    keys = assert_type(ds.get_partition_keys(fragment.partition_expression), dict[str, Any])
    assert keys == {"region": "north"}

    scan = data.scanner(
        columns={"area": ds.field("region"), "double": ds.field("amount") * 2},
        filter=north & (ds.field("amount") > 4),
    )
    assert_type(scan, ds.Scanner)
    assert isinstance(scan, ds.Scanner)
    assert scan.projected_schema.names == ["area", "double"]
    (item,) = scan.scan_batches()
    assert_type(item, ds.TaggedRecordBatch)
    assert isinstance(item, ds.TaggedRecordBatch)
    assert isinstance(item.fragment, ds.FileFragment)
    batch = assert_type(item.record_batch, pa.RecordBatch)
    assert isinstance(batch, pa.RecordBatch)
    assert batch.to_pylist() == [{"area": "north", "double": 14}]


def test_scan_node_ordering_is_keyword_only():
    source = ds.dataset(pa.table({"id": [2, 1]}))
    options = assert_type(
        ac.ScanNodeOptions(source, require_sequenced_output=True, implicit_ordering=True),
        ac.ScanNodeOptions,
    )
    assert isinstance(options, ac.ScanNodeOptions)
    with pytest.raises(TypeError):
        ac.ScanNodeOptions(source, True)  # ty: ignore[too-many-positional-arguments]


def test_reader_backed_scanner_is_single_use():
    table = pa.table({"a": [1, 2, 3]})
    scan = assert_type(
        ds.Scanner.from_batches(table.to_reader(), filter=ds.field("a") > 1), ds.Scanner
    )
    reader = assert_type(scan.to_reader(), pa.RecordBatchReader)
    assert isinstance(reader, pa.RecordBatchReader)
    assert reader.read_all().equals(table.slice(1))
    with pytest.raises(pa.ArrowInvalid):
        scan.to_table()


def test_substrait_expression_round_trip_filters_dataset():
    table = pa.table({"age": [17, None, 18]})
    encoded = assert_type(sub.serialize_schema(table.schema), sub.SubstraitSchema)
    assert isinstance(encoded, sub.SubstraitSchema)
    restored = assert_type(sub.deserialize_schema(encoded), pa.Schema)
    assert isinstance(restored, pa.Schema)
    assert restored.equals(table.schema)
    message = sub.serialize_expressions([pc.field("age") >= 18], ["adult"], restored)
    assert_type(message, memoryview)
    assert isinstance(message, memoryview)
    bound = assert_type(sub.deserialize_expressions(pa.py_buffer(message)), sub.BoundExpressions)
    assert isinstance(bound, sub.BoundExpressions)
    assert bound.schema.equals(table.schema)
    expressions = assert_type(bound.expressions, dict[str, pc.Expression])
    assert isinstance(expressions["adult"], pc.Expression)
    data = assert_type(ds.dataset(table), ds.InMemoryDataset)
    assert isinstance(data, ds.InMemoryDataset)
    assert data.to_table(filter=expressions["adult"]).to_pylist() == [{"age": 18}]


def test_acero_grouped_aggregation_as_table_and_reader():
    table = pa.table({"key": ["a", "b", "a", "b"], "value": [2, 4, 3, -1]})
    aggregate = ac.AggregateNodeOptions([("value", "hash_sum", None, "total")], keys=["key"])
    pipeline = ac.Declaration.from_sequence(
        [
            ac.Declaration("table_source", ac.TableSourceNodeOptions(table)),
            ac.Declaration("filter", ac.FilterNodeOptions(pc.field("value") > 0)),
            ac.Declaration("aggregate", aggregate),
            ac.Declaration("order_by", ac.OrderByNodeOptions([("total", "ascending")])),
        ]
    )
    assert_type(pipeline, ac.Declaration)
    assert isinstance(pipeline, ac.Declaration)
    result = assert_type(pipeline.to_table(use_threads=False), pa.Table)
    assert isinstance(result, pa.Table)
    assert result.to_pylist() == [{"key": "b", "total": 4}, {"key": "a", "total": 5}]
    reader = assert_type(pipeline.to_reader(), pa.RecordBatchReader)
    assert isinstance(reader, pa.RecordBatchReader)
    assert reader.read_all().equals(result)


def test_flight_info_round_trip_preserves_binary_metadata():
    schema = pa.schema([("value", pa.int32())])
    descriptor = fl.FlightDescriptor.for_path("reports", b"daily")
    endpoint = fl.FlightEndpoint(fl.Ticket(b"\x00\xff"), [], app_metadata=b"part")
    info = fl.FlightInfo(schema, descriptor, [endpoint], total_records=2, app_metadata=b"dataset")
    message = assert_type(info.serialize(), bytes)
    assert isinstance(message, bytes)
    restored = assert_type(fl.FlightInfo.deserialize(message), fl.FlightInfo)
    assert isinstance(restored, fl.FlightInfo)
    assert assert_type(restored.schema, pa.Schema | None) == schema
    assert assert_type(restored.descriptor.path, list[bytes] | None) == [b"reports", b"daily"]
    assert restored.descriptor.command is None
    assert restored.total_records == 2
    assert restored.app_metadata == b"dataset"
    (part,) = assert_type(restored.endpoints, list[fl.FlightEndpoint])
    assert isinstance(part, fl.FlightEndpoint)
    assert assert_type(part.ticket.ticket, bytes) == b"\x00\xff"
    assert part.app_metadata == b"part"


def test_local_file_selector_recursion_and_missing_paths(tmp_path: Path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "data").write_bytes(b"abc")
    local = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    (directory,) = assert_type(local.get_file_info(fs.FileSelector("")), list[fs.FileInfo])
    assert isinstance(directory, fs.FileInfo)
    assert directory.type == fs.FileType.Directory
    entries = local.get_file_info(fs.FileSelector("", recursive=True))
    assert {entry.path: entry.size for entry in entries} == {"nested": None, "nested/data": 3}
    missing = assert_type(local.get_file_info("missing"), fs.FileInfo)
    assert isinstance(missing, fs.FileInfo)
    assert missing.type == fs.FileType.NotFound
    assert local.get_file_info(fs.FileSelector("missing", allow_not_found=True)) == []
    with pytest.raises(FileNotFoundError):
        local.get_file_info(fs.FileSelector("missing"))


def test_pandas_nullable_integer_and_named_index_round_trip():
    frame = pd.DataFrame({"n": pd.array([1, None, 3], dtype="Int64")})
    frame.index = pd.Index([10, 20, 30], name="row_id")
    table = assert_type(pa.Table.from_pandas(frame), pa.Table)
    assert isinstance(table, pa.Table)
    assert table.column_names == ["n", "row_id"]
    assert table["n"].to_pylist() == [1, None, 3]
    restored = assert_type(table.to_pandas(), pd.DataFrame)
    assert isinstance(restored, pd.DataFrame)
    pd.testing.assert_frame_equal(restored, frame)


def test_interchange_preserves_null_bitmap_without_copying():
    values = pa.array([1, None, 3], type=pa.int64())
    table = pa.table({"n": values})
    protocol = assert_type(table.__dataframe__(allow_copy=False), _PyArrowDataFrame)
    assert isinstance(protocol, _PyArrowDataFrame)
    column = assert_type(protocol.get_column_by_name("n"), _PyArrowColumn)
    assert isinstance(column, _PyArrowColumn)
    assert column.null_count == 1
    buffers = assert_type(column.get_buffers(), ColumnBuffers)
    assert buffers["validity"] is not None
    data = values.buffers()[1]
    assert data is not None
    assert buffers["data"][0].ptr == data.address
    restored = assert_type(from_dataframe(protocol, allow_copy=False), pa.Table)
    assert isinstance(restored, pa.Table)
    assert restored.equals(table)
    restored_data = restored["n"].chunk(0).buffers()[1]
    assert restored_data is not None
    assert restored_data.address == data.address
