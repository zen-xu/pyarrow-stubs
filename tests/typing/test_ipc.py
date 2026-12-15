from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.lib as lib

from typing_extensions import assert_type


if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


def test_read_options():
    options = ipc.IpcReadOptions(
        ensure_native_endian=True,
        ensure_alignment=ipc.Alignment.At64Byte,
        use_threads=False,
        included_fields=[1],
    )
    assert_type(options.ensure_native_endian, bool)
    assert_type(options.ensure_alignment, ipc.Alignment)
    assert_type(options.use_threads, bool)
    assert_type(options.included_fields, list[int])
    options.included_fields = [0, 2]
    options.ensure_alignment = ipc.Alignment.DataTypeSpecific
    options.ensure_alignment = ipc.Alignment.Any
    ipc.IpcReadOptions(False)  # E: too-many-positional-arguments
    ipc.IpcReadOptions(included_fields=["name"])  # E: invalid-argument-type
    ipc.IpcReadOptions(ensure_alignment="64")  # E: invalid-argument-type


def test_write_options():
    options = ipc.IpcWriteOptions(
        metadata_version=ipc.MetadataVersion.V5,
        allow_64bit=True,
        use_legacy_format=False,
        compression=pa.Codec("zstd", compression_level=3),
        use_threads=True,
        emit_dictionary_deltas=True,
        unify_dictionaries=True,
    )
    assert_type(options.metadata_version, pa.MetadataVersion)
    assert_type(options.allow_64bit, bool)
    assert_type(options.use_legacy_format, bool)
    assert_type(options.compression, Literal["lz4", "zstd"] | None)
    assert_type(options.use_threads, bool)
    assert_type(options.emit_dictionary_deltas, bool)
    assert_type(options.unify_dictionaries, bool)
    options.compression = "lz4"
    options.compression = None
    options.compression = pa.Codec("zstd")
    options.metadata_version = ipc.MetadataVersion.V4
    ipc.IpcWriteOptions(compression="gzip")  # E: invalid-argument-type
    ipc.IpcWriteOptions(metadata_version=5)  # E: invalid-argument-type
    ipc.IpcWriteOptions(ipc.MetadataVersion.V5)  # E: too-many-positional-arguments


def test_stream_writer():
    batch = pa.RecordBatch.from_arrays([pa.array([1, 2])], names=["id"])
    table = pa.Table.from_batches([batch])
    sink = pa.BufferOutputStream()
    options = ipc.IpcWriteOptions(compression="lz4")
    with ipc.new_stream(sink, batch.schema, options=options) as writer:
        assert_type(writer, ipc.RecordBatchStreamWriter)
        assert_type(writer.write(batch), None)
        assert_type(writer.write(table), None)
        assert_type(writer.write_batch(batch, custom_metadata={b"part": b"1"}), None)
        assert_type(writer.write_batch(batch, custom_metadata={"part": "2"}), None)
        assert_type(writer.write_table(table, max_chunksize=1), None)
        stats = writer.stats
        assert_type(stats, ipc.WriteStats)
        assert_type(stats.num_messages, int)
        assert_type(stats.num_record_batches, int)
        assert_type(stats.num_dictionary_batches, int)
        assert_type(stats.num_dictionary_deltas, int)
        assert_type(stats.num_replaced_dictionaries, int)
        writer.write(batch.schema)  # E: invalid-argument-type
        writer.write_batch(table)  # E: invalid-argument-type
        writer.write_table(batch)  # E: invalid-argument-type
        writer.write_batch(batch, custom_metadata={"part": 1})  # E: invalid-argument-type
    direct = ipc.RecordBatchStreamWriter(BytesIO(), batch.schema)
    assert_type(direct.close(), None)
    ipc.RecordBatchStreamWriter(
        BytesIO(),
        batch.schema,
        use_legacy_format=True,  # E: unknown-argument
    )
    ipc.new_stream(sink, batch.schema, options=ipc.IpcReadOptions())  # E: invalid-argument-type


def test_stream_reader():
    source = pa.input_stream(Path("records.arrows"))
    options = ipc.IpcReadOptions(included_fields=[0])
    with ipc.open_stream(source, options=options, memory_pool=pa.default_memory_pool()) as reader:
        assert_type(reader, ipc.RecordBatchStreamReader)
        assert_type(reader.schema, pa.Schema)
        assert_type(next(iter(reader)), pa.RecordBatch)
        assert_type(reader.read_next_batch(), pa.RecordBatch)
        annotated = reader.read_next_batch_with_custom_metadata()
        assert_type(annotated, lib.RecordBatchWithMetadata)
        assert_type(annotated.batch, pa.RecordBatch)
        assert_type(annotated.custom_metadata, pa.KeyValueMetadata | None)
        batches = reader.iter_batches_with_custom_metadata()
        assert_type(batches, Iterator[lib.RecordBatchWithMetadata])
        batch, metadata = next(batches)
        assert_type(batch, pa.RecordBatch)
        assert_type(metadata, pa.KeyValueMetadata | None)
        stats = reader.stats
        assert_type(stats, ipc.ReadStats)
        assert_type(stats.num_messages, int)
        assert_type(stats.num_record_batches, int)
        assert_type(stats.num_dictionary_batches, int)
        assert_type(stats.num_dictionary_deltas, int)
        assert_type(stats.num_replaced_dictionaries, int)
        assert_type(reader.cast(reader.schema), pa.RecordBatchReader)
    stream = ipc.RecordBatchStreamReader(BytesIO(), options=options)
    assert_type(stream.read_pandas(use_threads=False), pd.DataFrame)
    assert_type(ipc.open_stream(Path("records.arrows")).read_all(), pa.Table)
    ipc.open_stream(source, options)  # E: too-many-positional-arguments
    ipc.open_stream(source, options=ipc.IpcWriteOptions())  # E: invalid-argument-type


def test_batch_reader_factories():
    batch = pa.RecordBatch.from_arrays([pa.array([1])], names=["id"])
    batches = (batch for _ in range(3))
    reader = pa.RecordBatchReader.from_batches(batch.schema, batches)
    assert_type(reader, ipc.RecordBatchReader)
    imported = ipc.RecordBatchReader.from_stream(reader, schema=batch.schema)
    assert_type(imported, pa.RecordBatchReader)
    assert_type(imported.read_all(), pa.Table)
    assert_type(imported.close(), None)
    ipc.RecordBatchReader.from_stream(b"not a C stream")  # E: invalid-argument-type
    pa.RecordBatchReader.from_batches(batch.schema, [batch.schema])  # E: invalid-argument-type
    reader.cast([pa.int64()])  # E: invalid-argument-type


def test_ipc_file_round_trip():
    batch = pa.RecordBatch.from_arrays([pa.array([1, 2])], names=["id"])
    metadata = pa.KeyValueMetadata({b"part": b"1"})
    sink = pa.BufferOutputStream()
    with ipc.new_file(
        sink, batch.schema, options=ipc.IpcWriteOptions(), metadata={"file": "meta"}
    ) as writer:
        assert_type(writer, ipc.RecordBatchFileWriter)
        assert_type(writer.write_batch(batch, custom_metadata=metadata), None)
        assert_type(writer.stats, ipc.WriteStats)
    buf = sink.getvalue()
    with ipc.open_file(
        buf, footer_offset=buf.size, memory_pool=pa.default_memory_pool()
    ) as reader:
        assert_type(reader, ipc.RecordBatchFileReader)
        assert_type(reader.num_record_batches, int)
        assert_type(reader.count_rows(), int)
        assert_type(reader.metadata, dict[bytes, bytes] | None)
        assert_type(reader.schema, pa.Schema)
        assert_type(reader.get_batch(0), pa.RecordBatch)
        assert_type(reader.get_record_batch(0), pa.RecordBatch)
        annotated = reader.get_batch_with_custom_metadata(0)
        assert_type(annotated, lib.RecordBatchWithMetadata)
        assert_type(annotated.custom_metadata, pa.KeyValueMetadata | None)
        assert_type(reader.stats, ipc.ReadStats)
        assert_type(reader.read_all(), pa.Table)
        assert_type(reader.read_pandas(), pd.DataFrame)
        reader.get_batch("0")  # E: invalid-argument-type
    path = Path("records.arrow")
    with ipc.RecordBatchFileWriter(path, batch.schema, metadata={b"file": b"meta"}) as file_writer:
        assert_type(file_writer.write(batch), None)
    assert_type(ipc.RecordBatchFileReader(path).get_batch(0), pa.RecordBatch)
    assert_type(ipc.open_file(memoryview(buf)), ipc.RecordBatchFileReader)
    assert_type(ipc.open_file(buf.to_pybytes()), ipc.RecordBatchFileReader)
    ipc.new_file(buf, batch.schema)  # E: invalid-argument-type
    ipc.open_file(path, footer_offset="end")  # E: invalid-argument-type


def test_ipc_messages():
    messages = ipc.MessageReader.open_stream(pa.memory_map("records.arrows"))
    assert_type(messages, pa.MessageReader)
    header = messages.read_next_message()
    assert_type(header, ipc.Message)
    assert_type(header.type, str)
    assert_type(header.metadata, pa.Buffer)
    assert_type(header.metadata_version, ipc.MetadataVersion)
    assert_type(header.body, pa.Buffer | None)
    pool = pa.default_memory_pool()
    encoded = header.serialize(alignment=64, memory_pool=pool)
    assert_type(encoded, pa.Buffer)
    copy = ipc.read_message(encoded)
    assert_type(copy, pa.Message)
    assert_type(header.equals(copy), bool)
    sink = pa.BufferOutputStream()
    assert_type(header.serialize_to(sink, alignment=64, memory_pool=pool), None)
    assert_type(ipc.read_message(sink.getvalue().to_pybytes()), ipc.Message)
    message = next(iter(messages))
    assert_type(message, ipc.Message)
    memo = pa.DictionaryMemo()
    schema = ipc.read_schema(header, dictionary_memo=memo)
    assert_type(schema, pa.Schema)
    assert_type(ipc.read_schema(encoded), pa.Schema)
    assert_type(ipc.read_schema(pa.BufferReader(encoded)), pa.Schema)
    batch = ipc.read_record_batch(message, schema, dictionary_memo=memo)
    assert_type(batch, pa.RecordBatch)
    assert_type(ipc.get_record_batch_size(batch), int)
    assert_type(ipc.read_record_batch(message.serialize(), schema), pa.RecordBatch)
    assert_type(
        ipc.read_record_batch(pa.BufferReader(message.serialize()), schema), pa.RecordBatch
    )
    header.serialize_to(BytesIO())  # E: invalid-argument-type
    ipc.read_record_batch(message, batch)  # E: invalid-argument-type
    ipc.read_message(42)  # E: invalid-argument-type


def test_tensor_serialization():
    tensor = pa.Tensor.from_numpy(np.arange(6).reshape(2, 3))
    size = ipc.get_tensor_size(tensor)
    assert_type(size, int)
    data = pa.allocate_buffer(size)
    with pa.FixedSizeBufferWriter(data) as sink:
        assert_type(ipc.write_tensor(tensor, sink), int)
    assert_type(ipc.read_tensor(pa.BufferReader(data)), pa.Tensor)
    assert_type(ipc.read_tensor(data), pa.Tensor)
    ipc.write_tensor(tensor, data)  # E: invalid-argument-type
    ipc.get_tensor_size(data)  # E: invalid-argument-type


def test_pandas_serialization():
    df = pd.DataFrame({"id": [1, 2]})
    encoded = ipc.serialize_pandas(df, nthreads=2, preserve_index=True)
    assert_type(encoded, pa.Buffer)
    assert_type(ipc.deserialize_pandas(encoded, use_threads=False), pd.DataFrame)
    assert_type(pa.deserialize_pandas(encoded.to_pybytes()), pd.DataFrame)
    assert_type(ipc.open_stream(memoryview(encoded)), ipc.RecordBatchStreamReader)
    assert_type(ipc.open_stream(encoded.to_pybytes()), ipc.RecordBatchStreamReader)
    ipc.serialize_pandas(df, 2)  # E: too-many-positional-arguments
    ipc.deserialize_pandas(df)  # E: invalid-argument-type
