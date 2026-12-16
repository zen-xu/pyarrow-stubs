from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import pyarrow.json as paj
import pyarrow.orc as orc
import pyarrow.parquet as pq
import pytest

from pyarrow._json import JSONStreamingReader
from typing_extensions import assert_type


@pytest.fixture
def records() -> pa.Table:
    return pa.table({"id": [1, 2, 3], "label": ["a,b", None, 'say "hi"']})


def test_csv_quoting_and_projected_stream(records: pa.Table):
    sink = pa.BufferOutputStream()
    with csv.CSVWriter(sink, records.schema) as writer:
        assert assert_type(writer.write_table(records), None) is None
    data = assert_type(sink.getvalue(), pa.Buffer)
    assert isinstance(data, pa.Buffer)
    table = assert_type(
        csv.read_csv(data, convert_options=csv.ConvertOptions(strings_can_be_null=True)), pa.Table
    )
    assert isinstance(table, pa.Table)
    assert table.equals(records)

    options = csv.ConvertOptions(include_columns=["id"], column_types={"id": pa.int32()})
    reader = assert_type(csv.open_csv(data, convert_options=options), csv.CSVStreamingReader)
    assert isinstance(reader, csv.CSVStreamingReader)
    batch = assert_type(reader.read_next_batch(), pa.RecordBatch)
    assert isinstance(batch, pa.RecordBatch)
    assert batch.schema == pa.schema([("id", pa.int32())])
    assert batch.to_pydict() == {"id": [1, 2, 3]}
    with pytest.raises(StopIteration):
        reader.read_next_batch()


def test_json_explicit_schema_and_unexpected_fields():
    data = pa.py_buffer(b'{"id":1,"extra":true}\n{"id":null}\n')
    schema = pa.schema([("id", pa.int32())])
    options = paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore")
    table = assert_type(paj.read_json(data, parse_options=options), pa.Table)
    assert isinstance(table, pa.Table)
    assert table.schema == schema
    assert table.to_pydict() == {"id": [1, None]}
    reader = assert_type(paj.open_json(data, parse_options=options), JSONStreamingReader)
    assert isinstance(reader, JSONStreamingReader)
    batch = assert_type(reader.read_next_batch(), pa.RecordBatch)
    assert isinstance(batch, pa.RecordBatch)
    assert batch.equals(table.to_batches()[0])
    strict = paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="error")
    with pytest.raises(pa.ArrowInvalid):
        paj.read_json(data, parse_options=strict)


def test_ipc_stream_batch_metadata(records: pa.Table):
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, records.schema) as writer:
        batch = records.to_batches()[0]
        assert assert_type(writer.write_batch(batch, custom_metadata={"part": "1"}), None) is None
        writer.write_batch(batch.slice(1))
    with ipc.open_stream(sink.getvalue()) as reader:
        assert_type(reader, ipc.RecordBatchStreamReader)
        assert isinstance(reader, ipc.RecordBatchStreamReader)
        first = reader.read_next_batch_with_custom_metadata()
        metadata = assert_type(first.custom_metadata, pa.KeyValueMetadata | None)
        assert isinstance(metadata, pa.KeyValueMetadata)
        assert metadata[b"part"] == b"1"
        assert isinstance(assert_type(first.batch, pa.RecordBatch), pa.RecordBatch)
        assert first.batch.equals(batch)
        remaining = assert_type(reader.read_all(), pa.Table)
        assert isinstance(remaining, pa.Table)
        assert remaining.equals(records.slice(1))


def test_ipc_file_random_access_and_projection(records: pa.Table):
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, records.schema, metadata={"source": "test"}) as writer:
        writer.write_table(records, max_chunksize=2)
    options = ipc.IpcReadOptions(included_fields=[1])
    with ipc.open_file(sink.getvalue(), options=options) as reader:
        assert_type(reader, ipc.RecordBatchFileReader)
        assert isinstance(reader, ipc.RecordBatchFileReader)
        assert assert_type(reader.metadata, dict[bytes, bytes] | None) == {b"source": b"test"}
        assert assert_type(reader.num_record_batches, int) == 2
        last = assert_type(reader.get_batch(1), pa.RecordBatch)
        assert isinstance(last, pa.RecordBatch)
        assert last.equals(records.select(["label"]).slice(2).to_batches()[0])
        assert assert_type(reader.read_all(), pa.Table).equals(records.select(["label"]))


def test_parquet_row_groups_and_filtering(records: pa.Table, tmp_path: Path):
    path = tmp_path / "records.parquet"
    with pq.ParquetWriter(path, records.schema) as writer:
        writer.add_key_value_metadata({"source": "test"})
        assert assert_type(writer.write_table(records, row_group_size=2), None) is None
    with pq.ParquetFile(path) as reader:
        meta = assert_type(reader.metadata, pq.FileMetaData)
        assert isinstance(meta, pq.FileMetaData)
        assert meta.num_row_groups == 2
        values = assert_type(meta.metadata, dict[bytes, bytes] | None)
        assert values is not None and values[b"source"] == b"test"
        group = assert_type(meta.row_group(0), pq.RowGroupMetaData)
        assert isinstance(group, pq.RowGroupMetaData)
        assert group.num_rows == 2
        stats = assert_type(group.column(1).statistics, pq.Statistics | None)
        assert isinstance(stats, pq.Statistics)
        assert stats.null_count == 1
        batches = assert_type(reader.iter_batches(row_groups=[1]), Iterator[pa.RecordBatch])
        (batch,) = batches
        assert isinstance(batch, pa.RecordBatch)
        assert batch.equals(records.slice(2).to_batches()[0])
    filtered = assert_type(
        pq.read_table(path, columns=["label"], filters=[("id", ">", 1)]), pa.Table
    )
    assert isinstance(filtered, pa.Table)
    assert filtered.equals(records.slice(1).select(["label"]))


def test_feather_projection_order(records: pa.Table):
    sink = pa.BufferOutputStream()
    assert assert_type(feather.write_feather(records, sink), None) is None
    data = sink.getvalue()
    reordered = assert_type(feather.read_table(pa.BufferReader(data), columns=[1, 0]), pa.Table)
    assert isinstance(reordered, pa.Table)
    assert reordered.equals(records.select(["label", "id"]))
    named = assert_type(feather.read_table(pa.BufferReader(data), columns=["label"]), pa.Table)
    assert isinstance(named, pa.Table)
    assert named.equals(records.select(["label"]))


def test_orc_stripe_and_table(records: pa.Table):
    sink = pa.BufferOutputStream()
    with orc.ORCWriter(sink) as writer:
        assert assert_type(writer.write(records), None) is None
    reader = orc.ORCFile(sink.getvalue())
    assert assert_type(reader.nstripes, int) == 1
    assert assert_type(reader.schema, pa.Schema) == records.schema
    stripe = assert_type(reader.read_stripe(0, columns=[1]), pa.RecordBatch)
    assert isinstance(stripe, pa.RecordBatch)
    assert stripe.equals(records.select(["label"]).to_batches()[0])
    table = assert_type(reader.read(), pa.Table)
    assert isinstance(table, pa.Table)
    assert table.equals(records)


def test_buffer_random_reads_preserve_cursor():
    with pa.BufferReader(b"abcdef") as reader:
        prefix = assert_type(reader.read_buffer(2), pa.Buffer)
        assert isinstance(prefix, pa.Buffer)
        assert prefix.to_pybytes() == b"ab"
        tail = assert_type(reader.read_at(2, offset=4), bytes)
        assert isinstance(tail, bytes)
        assert tail == b"ef"
        assert assert_type(reader.tell(), int) == 2
        assert assert_type(reader.read(), bytes) == b"cdef"


def test_stream_compression_from_extension(tmp_path: Path):
    path = tmp_path / "data.gz"
    with assert_type(pa.output_stream(path), pa.NativeFile) as sink:
        assert isinstance(sink, pa.NativeFile)
        assert assert_type(sink.write(b"payload"), int) == 7
    assert path.read_bytes().startswith(b"\x1f\x8b")
    with assert_type(pa.input_stream(path), pa.NativeFile) as source:
        assert isinstance(source, pa.NativeFile)
        assert assert_type(source.read(), bytes) == b"payload"
