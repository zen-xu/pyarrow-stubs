from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.orc as orc

    from pyarrow import _orc, fs


_Codec = Literal["UNCOMPRESSED", "ZLIB", "SNAPPY", "LZ4", "ZSTD"]


def test_orc_file():
    file = orc.ORCFile(Path("data.orc"))
    assert_type(file.reader, _orc.ORCReader)
    assert_type(file.metadata, pa.KeyValueMetadata)
    assert_type(file.schema, pa.Schema)
    assert_type(file.nrows, int)
    assert_type(file.nstripes, int)
    assert_type(file.file_version, str)
    assert_type(file.software_version, str)
    assert_type(file.compression, _Codec)
    assert_type(file.compression_size, int)
    assert_type(file.writer, str | int)
    assert_type(file.writer_version, str)
    assert_type(file.row_index_stride, int)
    assert_type(file.nstripe_statistics, int)
    assert_type(file.content_length, int)
    assert_type(file.stripe_statistics_length, int)
    assert_type(file.file_footer_length, int)
    assert_type(file.file_postscript_length, int)
    assert_type(file.file_length, int)
    assert_type(file.read_stripe(0, columns=["id"]), pa.RecordBatch)
    assert_type(file.read(columns=[1, 0]), pa.Table)
    file.read_stripe("0")  # E: invalid-argument-type
    file.read(columns=[0, "id"])  # E: invalid-argument-type


def test_orc_reader():
    reader = _orc.ORCReader(memory_pool=pa.default_memory_pool())
    assert_type(reader.open(Path("data.orc"), use_memory_map=False), None)
    assert_type(reader.metadata(), pa.KeyValueMetadata)
    assert_type(reader.schema(), pa.Schema)
    assert_type(reader.nrows(), int)
    assert_type(reader.nstripes(), int)
    assert_type(reader.file_version(), str)
    assert_type(reader.software_version(), str)
    assert_type(reader.compression(), _Codec)
    assert_type(reader.compression_size(), int)
    assert_type(reader.row_index_stride(), int)
    assert_type(reader.writer(), str | int)
    assert_type(reader.writer_version(), str)
    assert_type(reader.nstripe_statistics(), int)
    assert_type(reader.content_length(), int)
    assert_type(reader.stripe_statistics_length(), int)
    assert_type(reader.file_footer_length(), int)
    assert_type(reader.file_postscript_length(), int)
    assert_type(reader.file_length(), int)
    assert_type(reader.serialized_file_tail(), bytes)
    assert_type(reader.read_stripe(0, ["id"]), pa.RecordBatch)
    assert_type(reader.read(["id"]), pa.Table)
    reader.read_stripe(0, [0])  # E: invalid-argument-type
    reader.read([1])  # E: invalid-argument-type


def test_orc_writer():
    table = pa.table({"id": [1, 2]})
    sink = pa.BufferOutputStream()
    with orc.ORCWriter(
        sink,
        file_version="0.12",
        batch_size=512,
        stripe_size=65536,
        compression="zstd",
        compression_block_size=4096,
        compression_strategy="speed",
        row_index_stride=1024,
        padding_tolerance=0.1,
        dictionary_key_size_threshold=0.75,
        bloom_filter_columns={0},
        bloom_filter_fpp=0.01,
    ) as writer:
        assert_type(writer, orc.ORCWriter)
        assert_type(writer.is_open, bool)
        assert_type(writer.writer, _orc.ORCWriter)
        assert_type(writer.write(table), None)
        writer.write(table.to_batches()[0])  # E: invalid-argument-type
    assert_type(writer.close(), None)
    assert_type(orc.ORCFile(sink.getvalue()).read_stripe(0, [0]), pa.RecordBatch)
    orc.ORCWriter(sink, file_version="1.0")  # E: invalid-argument-type
    orc.ORCWriter(sink, compression="gzip")  # E: invalid-argument-type
    orc.ORCWriter(sink, bloom_filter_columns=["id"])  # E: invalid-argument-type


def test_native_orc_writer():
    writer = _orc.ORCWriter()
    assert_type(
        writer.open(BytesIO(), compression="SNAPPY", compression_strategy="COMPRESSION"), None
    )
    assert_type(writer.write(pa.table({"id": [1]})), None)
    assert_type(writer.close(), None)
    writer.open("data.orc", compression_strategy="size")  # E: invalid-argument-type
    writer.write([1])  # E: invalid-argument-type


def test_orc_table_io():
    path = Path("data.orc")
    table = pa.table({"id": [1, 2]})
    assert_type(orc.write_table(table, path, compression="ZLIB", bloom_filter_columns=[0]), None)
    assert_type(orc.read_table(path, columns=["id"], filesystem=fs.LocalFileSystem()), pa.Table)
    assert_type(orc.read_table(BytesIO(), columns=[0]), pa.Table)
    orc.read_table(path, columns=[1.5])  # E: invalid-argument-type
    orc.write_table(table, path, "0.11")  # E: too-many-positional-arguments
    orc.write_table(table, path, compression="brotli")  # E: invalid-argument-type
