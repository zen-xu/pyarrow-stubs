from types import EllipsisType
from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc

from typing_extensions import assert_type


def test_expression_composition():
    x = pc.field("price")
    y = pc.field(1)
    assert_type(pc.field(("customer", "name")), pc.Expression)
    assert_type(pc.field("customer", "name").isin(["a", "b"]), pc.Expression)
    assert_type(pc.scalar(None), pc.Expression)
    assert_type(pc.scalar(pa.scalar(3)), pc.Expression)
    assert_type((x + y) / (x - y) * 100, pc.Expression)
    assert_type((x == y) | (x != pc.scalar(0)), pc.Expression)
    assert_type((x > 1) & (y <= 2), pc.Expression)
    assert_type((x < y) | (x >= 0), pc.Expression)
    assert_type(x.is_valid() & ~x.is_nan(), pc.Expression)
    assert_type(x.is_null(nan_is_null=True), pc.Expression)
    assert_type(x.cast(pa.int32(), safe=False), pc.Expression)
    assert_type(x.cast(options=pc.CastOptions.unsafe(pa.int8())), pc.Expression)
    schema = pa.schema([("price", pa.float64())])
    buf = (x > 2).to_substrait(schema, allow_arrow_extensions=True)
    assert_type(buf, pa.Buffer)
    restored = pc.Expression.from_substrait(buf)
    assert_type(restored, pc.Expression)
    assert_type(restored.equals(pc.Expression.from_substrait(buf.to_pybytes())), bool)
    pc.field(["id"])  # E: invalid-argument-type
    x.isin(3)  # E: invalid-argument-type
    x.cast(options=pc.CountOptions())  # E: invalid-argument-type
    pc.Expression.from_substrait("encoded")  # E: invalid-argument-type


def test_function_discovery_and_dispatch():
    registry = pc.function_registry()
    assert_type(registry, pc.FunctionRegistry)
    assert_type(registry.list_functions(), list[str])
    assert_type(pc.list_functions(), list[str])
    assert_type(registry.get_function("add"), pc.Function)
    function = pc.get_function("sum")
    assert_type(function.name, str)
    assert_type(function.arity, int | EllipsisType)
    assert_type(function.num_kernels, int)
    assert_type(
        function.kind, Literal["scalar", "vector", "scalar_aggregate", "hash_aggregate", "meta"]
    )
    if isinstance(function, pc.ScalarFunction):
        assert_type(function.kernels, list[pc.ScalarKernel])
    if isinstance(function, pc.VectorFunction):
        assert_type(function.kernels, list[pc.VectorKernel])
    if isinstance(function, pc.ScalarAggregateFunction):
        assert_type(function.kernels, list[pc.ScalarAggregateKernel])
    if isinstance(function, pc.HashAggregateFunction):
        assert_type(function.kernels, list[pc.HashAggregateKernel])
        kernel: pc.Kernel = function.kernels[0]
        assert_type(kernel, pc.HashAggregateKernel)
    data = pa.array([1, None])
    pool = pa.default_memory_pool()
    function.call([data], pc.ScalarAggregateOptions(), memory_pool=pool)
    pc.call_function("random", [], pc.RandomOptions(initializer=42), length=20)
    registry.get_function(1)  # E: invalid-argument-type
    function.call([data], options={"skip_nulls": True})  # E: invalid-argument-type
    pc.call_function("sum", [data], memory_pool=1)  # E: invalid-argument-type


def test_user_defined_functions():
    def identity(ctx: pc.UdfContext, values: pa.Array) -> pa.Array:
        assert_type(ctx.batch_length, int)
        assert_type(ctx.memory_pool, pa.MemoryPool)
        return values

    def count(ctx: pc.UdfContext, values: pa.Array) -> pa.Int64Scalar:
        return pc.count(values, memory_pool=ctx.memory_pool)

    def stream(ctx: pc.UdfContext):
        def batch(context: pc.UdfContext) -> pa.StructArray:
            return pc.make_struct(pa.array([context.batch_length]), field_names=["n"])

        return batch

    registry = pc.FunctionRegistry()
    types: dict[str, pa.DataType] = {"values": pa.int64()}
    pc.register_scalar_function(
        identity,
        "copy",
        {"summary": "Copy", "description": "Return input"},
        types,
        pa.int64(),
        registry,
    )
    pc.register_vector_function(
        identity,
        "vector",
        {"summary": "Copy", "description": "Return input"},
        types,
        pa.int64(),
        registry,
    )
    pc.register_aggregate_function(
        count,
        "size",
        {"summary": "Count", "description": "Count valid"},
        types,
        pa.int64(),
        registry,
    )
    pc.register_tabular_function(
        stream,
        "stream",
        {"summary": "Stream", "description": "Emit rows"},
        {},
        pa.struct([("n", pa.int64())]),
        registry,
    )
    assert_type(
        pc.call_tabular_function("stream", [], func_registry=registry), pa.RecordBatchReader
    )
    bad_doc = {"summary": "Short"}
    pc.register_scalar_function(
        identity,
        "bad",
        bad_doc,  # E: invalid-argument-type
        types,
        pa.int64(),
    )
    pc.call_tabular_function("stream", func_registry=[])  # E: invalid-argument-type
