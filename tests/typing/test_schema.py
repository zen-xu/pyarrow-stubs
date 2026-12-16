from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.lib as lib

from typing_extensions import assert_type


def test_field_transformations():
    field = pa.field("id", pa.int32(), nullable=False, metadata={"unit": "kg"})
    assert_type(field, pa.Field[lib.Int32Type])
    assert_type(field.type, lib.Int32Type)
    assert_type(field.nullable, bool)
    assert_type(field.name, str)
    assert_type(field.metadata, dict[bytes, bytes] | None)
    assert_type(field.equals(field, check_metadata=True), bool)
    renamed = field.with_name("key").with_metadata({b"key": b"value"}).with_nullable(True)
    assert_type(renamed.remove_metadata(), pa.Field[lib.Int32Type])
    assert_type(renamed.with_type(pa.string()), pa.Field[lib.StringType])
    assert_type(pa.field("nested", pa.struct({"x": pa.int8()})).flatten(), list[pa.Field])
    assert_type(pa.field(b"key", "string"), pa.Field[pa.DataType])
    assert_type(pa.field(field), pa.Field[pa.DataType])
    pa.field("id")  # E: invalid-argument-type
    field.with_type("int32")  # E: invalid-argument-type


def test_schema_construction():
    fields = [pa.field("x", pa.float64()), pa.field("y", pa.int32())]
    assert_type(pa.schema(fields), pa.Schema)
    assert_type(pa.schema([("a", pa.string()), fields[0], ("b", "int64")]), pa.Schema)
    assert_type(pa.schema({"id": pa.int32()}, metadata={"k": "v"}), pa.Schema)
    assert_type(pa.schema(pa.schema(fields)), pa.Schema)
    assert_type(pa.Schema.from_pandas(pd.DataFrame(), preserve_index=False), pa.Schema)
    pa.schema([("id", 123)])  # E: invalid-argument-type


def test_schema_lookup():
    schema = pa.schema({"id": pa.int64()})
    assert_type(schema.names, list[str])
    assert_type(schema.types, list[pa.DataType])
    assert_type(schema[0], pa.Field[pa.DataType])
    assert_type(next(iter(schema)).type, pa.DataType)
    assert_type(schema.field(0), pa.Field[pa.DataType])
    assert_type(schema.field("id").type, pa.DataType)
    assert_type(schema.field(b"id").name, str)
    assert_type(schema.get_field_index("id"), int)
    assert_type(schema.get_all_field_indices("id"), list[int])
    schema["id"]  # E: invalid-argument-type
    schema.field_by_name("id")  # E: deprecated


def test_schema_transformations():
    schema = pa.schema({"id": pa.int64()})
    field = pa.field("name", pa.string())
    assert_type(schema.append(field), pa.Schema)
    assert_type(schema.insert(0, field), pa.Schema)
    assert_type(schema.set(0, field), pa.Schema)
    assert_type(schema.remove(0), pa.Schema)
    assert_type(schema.empty_table(), pa.Table)
    assert_type(schema.serialize(memory_pool=pa.default_memory_pool()), pa.Buffer)
    assert_type(schema.to_string(show_schema_metadata=False, element_size_limit=50), str)
    assert_type(schema.equals(schema, check_metadata=True), bool)
    assert_type(
        pa.unify_schemas([schema, schema.append(field)], promote_options="permissive"), pa.Schema
    )
    pa.unify_schemas([schema], promote_options="unsafe")  # E: invalid-argument-type


def test_schema_metadata():
    schema = pa.schema({"x": pa.bool_()})
    assert_type(schema.metadata, dict[bytes, bytes] | None)
    assert_type(schema.pandas_metadata, dict | None)
    assert_type(schema.with_metadata({"source": "test"}).remove_metadata(), pa.Schema)
    schema.add_metadata({"a": "b"})  # E: deprecated


def test_key_value_metadata():
    labels = {"a": "b"}
    metadata = pa.KeyValueMetadata(labels, x=b"y")
    assert_type(metadata["a"], bytes)
    assert_type(metadata[b"a"], bytes)
    assert_type(next(iter(metadata)), bytes)
    assert_type(metadata.get_all("x"), list[bytes])
    assert_type(metadata.to_dict(), dict[bytes, bytes])
    assert_type(metadata.equals(metadata), bool)
    assert_type(lib.ensure_metadata(labels), pa.KeyValueMetadata)
    assert_type(lib.ensure_metadata(None), pa.KeyValueMetadata)
    assert_type(lib.ensure_metadata(None, allow_none=True), None)
    assert_type(lib.ensure_metadata(None, allow_none=bool(labels)), pa.KeyValueMetadata | None)
    metadata[1]  # E: invalid-argument-type
    pa.KeyValueMetadata([("a", 1)])  # E: invalid-argument-type
    metadata.items()[0]  # E: not-subscriptable


def test_schema_extension_protocol():
    class Provider:
        def __arrow_c_schema__(self):
            return pa.schema({"id": pa.int64()}).__arrow_c_schema__()

    assert_type(pa.schema(Provider()), pa.Schema)
    assert_type(pa.field("ts", pa.timestamp("ns")).type.unit, Literal["ns"])
