from datetime import datetime
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from typing_extensions import assert_type


if TYPE_CHECKING:
    from pyarrow import lib


def test_aggregate_widening_and_null_threshold():
    values = pa.array([120, None, 120], type=pa.int8())
    total = assert_type(pc.sum(values), pa.Int64Scalar)
    assert isinstance(total, pa.Int64Scalar)
    assert total.as_py() == 240

    first = assert_type(pc.first(values, min_count=3), pa.Int8Scalar)
    assert isinstance(first, pa.Int8Scalar)
    assert not first.is_valid

    bounds = assert_type(pc.min_max(values), pa.StructScalar)
    assert isinstance(bounds, pa.StructScalar)
    assert bounds.as_py() == {"min": 120, "max": 120}


def test_quantiles_and_frequency_rows():
    values = pa.array([1, 3, None, 3, 7])
    quantiles = assert_type(pc.quantile(values, [0.25, 0.75]), pa.DoubleArray)
    assert isinstance(quantiles, pa.DoubleArray)
    assert quantiles.to_pylist() == [2.5, 4.0]

    modes = assert_type(pc.mode(values, n=2), pa.StructArray)
    assert isinstance(modes, pa.StructArray)
    assert modes.to_pylist() == [{"mode": 3, "count": 2}, {"mode": 1, "count": 1}]


def test_broadcast_and_checked_arithmetic():
    values = pa.array([127, None, -1], type=pa.int8())
    one = pa.scalar(1, type=pa.int8())
    wrapped = assert_type(pc.add(one, values), pa.Int8Array)
    assert isinstance(wrapped, pa.Int8Array)
    assert wrapped.to_pylist() == [-128, None, 0]
    with pytest.raises(pa.ArrowInvalid, match="overflow"):
        pc.add_checked(values, one)

    root = pc.sqrt(pa.scalar(9))
    if TYPE_CHECKING:
        assert_type(root, pc.FloatScalar)
    assert isinstance(root, pa.DoubleScalar)
    assert root.as_py() == 3.0


def test_kleene_condition_and_selection():
    values = pa.array([1, None, None, 4])
    positive = assert_type(pc.greater(values, pa.scalar(0)), pa.BooleanArray)
    assert isinstance(positive, pa.BooleanArray)
    assert positive.to_pylist() == [True, None, None, True]
    mask = assert_type(
        pc.and_kleene(positive, pa.array([True, False, True, False])), pa.BooleanArray
    )
    assert isinstance(mask, pa.BooleanArray)
    assert mask.to_pylist() == [True, False, None, False]
    chosen = assert_type(pc.if_else(mask, values, pa.array([-1] * 4)), pa.Int64Array)
    assert isinstance(chosen, pa.Int64Array)
    assert chosen.to_pylist() == [1, -1, None, -1]


def test_chunked_running_mean_and_distinct_values():
    chunks = pa.chunked_array([[2, None], [4, 2]])
    means = pc.cumulative_mean(chunks, skip_nulls=True)
    unique = pc.unique(chunks)
    if TYPE_CHECKING:
        assert_type(means, pa.ChunkedArray[pa.DoubleScalar])
        assert_type(unique, pa.Array[pa.Int64Scalar])
    assert isinstance(means, pa.ChunkedArray)
    assert means.type == pa.float64()
    assert means.to_pylist() == [2.0, None, 3.0, 8 / 3]
    assert isinstance(unique, pa.Int64Array)
    assert unique.to_pylist() == [2, None, 4]


def test_set_lookup_and_null_matching():
    words = pa.array(["a", None, "z"])
    choices = pa.array([None, "a", "a"])
    indices = assert_type(pc.index_in(words, value_set=choices), pa.Int32Array)
    assert isinstance(indices, pa.Int32Array)
    assert indices.to_pylist() == [1, 0, None]
    options = pc.SetLookupOptions(choices, skip_nulls=True)
    found = assert_type(pc.is_in(words[1], options=options), pa.BooleanScalar)
    assert isinstance(found, pa.BooleanScalar)
    assert found.as_py() is False

    chunks = pa.chunked_array([words, words])
    positions = pc.index_in(chunks, options=options)
    matches = pc.is_in(chunks, value_set=choices)
    if TYPE_CHECKING:
        assert_type(positions, pa.ChunkedArray[pa.Int32Scalar])
        assert_type(matches, pa.ChunkedArray[pa.BooleanScalar])
    assert isinstance(positions, pa.ChunkedArray)
    assert positions.type == pa.int32()
    assert positions.to_pylist() == [1, None, None] * 2
    assert isinstance(matches, pa.ChunkedArray)
    assert matches.type == pa.bool_()
    assert matches.to_pylist() == [True, True, False] * 2
    with pytest.raises(TypeError):
        pc.is_in(words, choices, options=options)  # ty: ignore[no-matching-overload]


def test_sort_indices_and_filter_null_placement():
    words = pa.array(["b", None, "a", "b"])
    table = pa.table({"word": words, "id": [2, 3, 0, 1]})
    order = assert_type(
        pc.sort_indices(table, [("word", "ascending"), ("id", "descending")]), pa.UInt64Array
    )
    assert isinstance(order, pa.UInt64Array)
    assert order.to_pylist() == [2, 0, 3, 1]
    mask = pa.array([True, False, None, True])
    filtered = assert_type(
        pc.array_filter(words, mask, null_selection_behavior="emit_null"), pa.StringArray
    )
    assert isinstance(filtered, pa.StringArray)
    assert filtered.to_pylist() == ["b", None, "b"]


def test_string_offsets_and_regex_groups():
    words = pa.array(["é42", "abc", None], type=pa.large_string())
    chars = assert_type(pc.utf8_length(words), pa.Int64Array)
    assert isinstance(chars, pa.Int64Array)
    assert chars.to_pylist() == [3, 3, None]
    size = assert_type(pc.binary_length(words[0]), pa.Int64Scalar)
    assert isinstance(size, pa.Int64Scalar)
    assert size.as_py() == 4
    spans = assert_type(pc.extract_regex_span(words, r"(?P<num>\d+)"), pa.StructArray)
    assert isinstance(spans, pa.StructArray)
    assert spans.to_pylist() == [{"num": [2, 2]}, None, None]


def test_list_flatten_and_parent_positions():
    lists = pa.array([[1, None], None, [], [3]], pa.list_(pa.int32()))
    flat = pc.list_flatten(lists)
    if TYPE_CHECKING:
        assert_type(flat, pa.Array[pa.Scalar[lib.Int32Type]])
    assert isinstance(flat, pa.Int32Array)
    assert flat.to_pylist() == [1, None, 3]
    parents = assert_type(pc.list_parent_indices(lists), pa.Int64Array)
    assert isinstance(parents, pa.Int64Array)
    assert parents.to_pylist() == [0, 0, 3]


def test_temporal_parsing_and_week_origin():
    text = pa.array(["2024-02-29", "invalid", None])
    parsed = assert_type(pc.strptime(text, "%Y-%m-%d", "s", error_is_null=True), pa.TimestampArray)
    assert isinstance(parsed, pa.TimestampArray)
    assert parsed.type == pa.timestamp("s")
    assert parsed.to_pylist() == [datetime(2024, 2, 29), None, None]
    days = assert_type(pc.day_of_week(parsed, count_from_zero=False, week_start=7), pa.Int64Array)
    assert isinstance(days, pa.Int64Array)
    assert days.to_pylist() == [5, None, None]
    with pytest.raises(pa.ArrowInvalid):
        pc.strptime(text, "%Y-%m-%d", "s")


def test_registry_dispatch_with_serialized_options():
    registry = assert_type(pc.function_registry(), pc.FunctionRegistry)
    assert isinstance(registry, pc.FunctionRegistry)
    function = assert_type(registry.get_function("count"), pc.Function)
    assert isinstance(function, pc.ScalarAggregateFunction)
    assert function.kind == "scalar_aggregate"
    kernels = assert_type(function.kernels, list[pc.ScalarAggregateKernel])
    assert isinstance(kernels[0], pc.ScalarAggregateKernel)

    encoded = assert_type(pc.CountOptions("only_null").serialize(), pa.Buffer)
    assert isinstance(encoded, pa.Buffer)
    options = assert_type(pc.FunctionOptions.deserialize(encoded), pc.FunctionOptions)
    assert isinstance(options, pc.CountOptions)
    result = function.call([pa.array([1, None, 3])], options)
    assert isinstance(result, pa.Int64Scalar)
    assert result.as_py() == 1
