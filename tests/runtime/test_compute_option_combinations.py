from datetime import datetime

import pyarrow as pa
import pyarrow.compute as pc
import pytest


def test_required_options_replace_constructor_arguments():
    dates = pa.array(["2024-02", "bad"])
    parse = pc.StrptimeOptions("%Y-%m", "s", error_is_null=True)
    result = pc.strptime(dates, options=parse, memory_pool=pa.default_memory_pool())
    assert result.to_pylist() == [datetime(2024, 2, 1), None]
    with pytest.raises(TypeError, match="additional arguments"):
        pc.strptime(dates, "%Y-%m", "s", options=parse)  # ty: ignore[no-matching-overload]

    values = pa.array(["ABC", "xyz"])
    assert pc.ends_with(values, options={"pattern": "c", "ignore_case": True}).to_pylist() == [
        True,
        False,
    ]
    assert pc.starts_with(values, options=pc.MatchSubstringOptions("x")).to_pylist() == [
        False,
        True,
    ]
    assert pc.utf8_slice_codeunits(values, options={"start": 1}).to_pylist() == ["BC", "yz"]
    with pytest.raises(TypeError, match="additional arguments"):
        pc.starts_with(values, "x", options={"pattern": "x"})  # ty: ignore[no-matching-overload]


def test_lookup_and_selection_options_keep_kernel_inputs():
    values = pa.array([3, None, 5, 1])
    lookup = {"value_set": pa.array([None, 3]), "skip_nulls": True}
    assert pc.is_in(values, options=lookup).to_pylist() == [True, False, False, False]
    assert pc.index_in(values, options=lookup).to_pylist() == [1, None, None, None]
    with pytest.raises(TypeError, match="additional arguments"):
        pc.index_in(values, skip_nulls=True, options=lookup)  # ty: ignore[no-matching-overload]
    top = pc.select_k_unstable(values, options={"k": 2, "sort_keys": [("x", "descending")]})
    assert pc.take(values, top).to_pylist() == [5, 3]


def test_defaulted_and_variadic_options_are_exclusive():
    values = pa.array([2, None])
    assert not pc.sum(values, options={"min_count": 2}).is_valid
    assert pc.count(values, "all", options=None).as_py() == 2
    with pytest.raises(TypeError, match="additional arguments"):
        pc.count(values, "all", options=pc.CountOptions())  # ty: ignore[invalid-argument-type]
    result = pc.make_struct(values, options={"field_names": ["n"]})
    assert result.to_pylist() == [{"n": 2}, {"n": None}]
    with pytest.raises(TypeError, match="additional arguments"):
        pc.make_struct(values, field_names=["n"], options={})  # ty: ignore[no-matching-overload]
