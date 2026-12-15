from typing import TYPE_CHECKING

import pyarrow as pa

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow.gandiva as gd


def test_tree_builder():
    builder = gd.TreeExprBuilder()
    field = pa.field("count", pa.int32())
    count = builder.make_field(field)
    assert_type(count, gd.Node)
    assert_type(count.return_type(), pa.DataType)
    zero = builder.make_literal(0, pa.int32())
    assert_type(zero, gd.Node)
    positive = builder.make_function("greater_than", [count, zero], pa.bool_())
    assert_type(positive, gd.Node)
    special = builder.make_in_expression(count, {1, 3}, pa.int32())
    assert_type(special, gd.Node)
    either = builder.make_or([positive, special])
    assert_type(either, gd.Node)
    both = builder.make_and([positive, special])
    assert_type(both, gd.Node)
    condition = builder.make_condition(either)
    assert_type(condition, gd.Condition)
    assert_type(condition.root(), gd.Node)
    assert_type(condition.result(), pa.Field)
    selected = builder.make_if(both, count, zero, pa.int32())
    assert_type(selected, gd.Node)
    expression = builder.make_expression(selected, field)
    assert_type(expression, gd.Expression)
    assert_type(expression.root(), gd.Node)
    assert_type(expression.result(), pa.Field)
    builder.make_expression(positive, pa.bool_())  # E: invalid-argument-type
    builder.make_condition(expression)  # E: invalid-argument-type
    builder.make_if(condition, count, zero, pa.int32())  # E: invalid-argument-type


def test_filter_and_projector():
    batch = pa.record_batch({"enabled": [True, False]})
    pool = pa.default_memory_pool()
    config = gd.Configuration(optimize=False, dump_ir=True)
    builder = gd.TreeExprBuilder()
    field = batch.schema.field("enabled")
    node = builder.make_field(field)
    condition = builder.make_condition(node)
    predicate = gd.make_filter(batch.schema, condition, configuration=config)
    assert_type(predicate, gd.Filter)
    assert_type(predicate.llvm_ir, str)
    selection = predicate.evaluate(batch, pool, dtype=pa.int32())
    assert_type(selection, gd.SelectionVector)
    assert_type(selection.to_array(), pa.Array)
    expr = builder.make_expression(node, field)
    projector = gd.make_projector(
        batch.schema, [expr], pool, selection_mode="UINT32", configuration=config
    )
    assert_type(projector, gd.Projector)
    assert_type(projector.llvm_ir, str)
    assert_type(projector.evaluate(batch, selection), list[pa.Array])
    full = gd.make_projector(batch.schema, [expr], pool)
    assert_type(full.evaluate(batch), list[pa.Array])
    gd.make_filter(batch.schema, expr)  # E: invalid-argument-type
    gd.make_projector(batch.schema, [expr], pool, "INT8")  # E: invalid-argument-type
    projector.evaluate(batch, selection.to_array())  # E: invalid-argument-type


def test_function_registry():
    signatures = gd.get_registered_function_signatures()
    assert_type(signatures, list[gd.FunctionSignature])
    for signature in signatures:
        assert_type(signature.name(), str)
        assert_type(signature.param_types(), list[pa.DataType])
        assert_type(signature.return_type(), pa.DataType)
