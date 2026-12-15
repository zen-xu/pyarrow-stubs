from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.json as paj

    from pyarrow._json import JSONStreamingReader


def test_read_options():
    options = paj.ReadOptions(use_threads=False, block_size=4096)
    assert_type(options.use_threads, bool)
    assert_type(options.block_size, int)
    assert_type(options.equals(paj.ReadOptions()), bool)
    options.equals(paj.ParseOptions())  # E: invalid-argument-type
    paj.ReadOptions(block_size="4K")  # E: invalid-argument-type


def test_parse_options():
    schema = pa.schema([("id", pa.int64())])
    options = paj.ParseOptions(schema, newlines_in_values=True, unexpected_field_behavior="ignore")
    assert_type(options.explicit_schema, pa.Schema | None)
    assert_type(options.newlines_in_values, bool)
    assert_type(options.unexpected_field_behavior, Literal["ignore", "error", "infer"])
    assert_type(options.equals(paj.ParseOptions(unexpected_field_behavior="error")), bool)
    paj.ParseOptions(explicit_schema={"id": pa.int64()})  # E: invalid-argument-type
    paj.ParseOptions(unexpected_field_behavior="skip")  # E: invalid-argument-type


def test_read_json():
    read = paj.ReadOptions(block_size=1024)
    parse = paj.ParseOptions(explicit_schema=pa.schema([("id", pa.int32())]))
    source = BytesIO(b'{"id":1}\n')
    assert_type(paj.read_json(source, read, parse, pa.default_memory_pool()), pa.Table)
    assert_type(paj.read_json(Path("data.json.gz"), parse_options=parse), pa.Table)
    assert_type(paj.read_json(pa.py_buffer(source.getvalue())), pa.Table)
    paj.read_json(source, parse_options=read)  # E: invalid-argument-type
    paj.read_json(source, memory_pool=1024)  # E: invalid-argument-type


def test_open_json():
    source = pa.BufferReader(b'{"id":1}\n')
    reader = paj.open_json(source, paj.ReadOptions(), paj.ParseOptions(), pa.default_memory_pool())
    assert_type(reader, JSONStreamingReader)
    assert_type(reader.schema, pa.Schema)
    assert_type(reader.read_next_batch(), pa.RecordBatch)
    assert_type(reader.read_all(), pa.Table)
    assert_type(reader.close(), None)
    paj.open_json(source, read_options=paj.ParseOptions())  # E: invalid-argument-type
    paj.open_json({"id": 1})  # E: invalid-argument-type
