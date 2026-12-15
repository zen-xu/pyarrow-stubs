from typing import TYPE_CHECKING

import pyarrow as pa

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow.compute as pc
    import pyarrow.substrait as sub


def test_schema_messages():
    schema = pa.schema([("age", pa.int64())])
    encoded = sub.serialize_schema(schema)
    assert_type(encoded, sub.SubstraitSchema)
    assert_type(encoded.schema, memoryview)
    assert_type(encoded.expression, memoryview)
    restored = sub.SubstraitSchema(schema=encoded.schema, expression=encoded.expression)
    assert_type(sub.deserialize_schema(restored), pa.Schema)
    assert_type(sub.deserialize_schema(encoded.schema), pa.Schema)
    assert_type(sub.deserialize_schema(encoded.schema.tobytes()), pa.Schema)
    assert_type(sub.deserialize_schema(pa.py_buffer(encoded.schema)), pa.Schema)
    proto = restored.to_pysubstrait()
    assert_type(proto.SerializeToString(), bytes)
    assert_type(sub.BoundExpressions.from_substrait(proto), sub.BoundExpressions)
    sub.deserialize_schema(schema)  # E: invalid-argument-type


def test_bound_expressions():
    schema = pa.schema([("age", pa.int64())])
    expr = pc.field("age") >= 18
    message = sub.serialize_expressions([expr], ["adult"], schema, allow_arrow_extensions=True)
    assert_type(message, memoryview)
    bound = sub.deserialize_expressions(message)
    assert_type(bound, sub.BoundExpressions)
    assert_type(bound.schema, pa.Schema)
    assert_type(bound.expressions, dict[str, pc.Expression])
    assert_type(sub.BoundExpressions.from_substrait(message), sub.BoundExpressions)
    assert_type(sub.BoundExpressions.from_substrait(message.tobytes()), sub.BoundExpressions)
    assert_type(sub.deserialize_expressions(pa.py_buffer(message)), sub.BoundExpressions)
    sub.serialize_expressions(["age"], ["age"], schema)  # E: invalid-argument-type
    sub.BoundExpressions.from_substrait(expr)  # E: invalid-argument-type


def test_query_provider():
    def provide(names: list[str], schema: pa.Schema) -> pa.Table:
        return pa.table({names[-1]: [18]}, schema=schema)

    def query(plan: bytes):
        reader = sub.run_query(plan, table_provider=provide, use_threads=False)
        assert_type(reader, pa.RecordBatchReader)
        assert_type(sub.run_query(memoryview(plan)), pa.RecordBatchReader)
        assert_type(sub.run_query(pa.py_buffer(plan)), pa.RecordBatchReader)
        sub.run_query(plan, table_provider=lambda n, s: s)  # E: invalid-argument-type
        sub.run_query(plan, provide)  # E: too-many-positional-arguments

    assert_type(sub.get_supported_functions(), list[str])
    sub.run_query(42)  # E: invalid-argument-type
