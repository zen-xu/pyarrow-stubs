from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from pyarrow import lib
from typing_extensions import assert_type


def test_required_string_options():
    words = pa.array(["a:b"])
    data = pa.array([b"abc"])
    col = pc.field("text")
    match = pc.MatchSubstringOptions("b")
    assert_type(pc.ends_with(words, options=match), pa.BooleanArray)
    assert_type(pc.starts_with(words[0], options={"pattern": "a"}), pa.BooleanScalar)
    assert_type(pc.match_substring_regex(col, options=match), pc.Expression)
    assert_type(pc.ascii_center(words, options={"width": 5}), pa.StringArray)
    assert_type(pc.utf8_lpad(words, options=pc.PadOptions(5)), pa.StringArray)
    assert_type(pc.utf8_zero_fill(col, options={"width": 4}), pc.Expression)
    assert_type(pc.ascii_ltrim(words, options={"characters": "a"}), pa.StringArray)
    assert_type(pc.utf8_trim(col, options=pc.TrimOptions(" ")), pc.Expression)
    assert_type(pc.binary_slice(data[0], options={"start": 1}), pa.BinaryScalar)
    assert_type(pc.utf8_slice_codeunits(words, options=pc.SliceOptions(1)), pa.StringArray)
    replace = pc.ReplaceSliceOptions(0, 1, "x")
    assert_type(pc.binary_replace_slice(data, options=replace), pa.BinaryArray)
    assert_type(pc.utf8_replace_slice(words[0], options=replace), pa.StringScalar)
    assert_type(
        pc.replace_substring_regex(col, options={"pattern": "a", "replacement": "b"}),
        pc.Expression,
    )
    assert_type(pc.extract_regex(words, options={"pattern": "(?P<x>.+)"}), pa.StructArray)
    assert_type(pc.split_pattern_regex(col, options={"pattern": ":"}), pc.Expression)
    pc.ends_with(words)  # E: no-matching-overload
    pc.starts_with(words, "b", options=match)  # E: no-matching-overload
    pc.binary_slice(data, step=2, options={"start": 1})  # E: no-matching-overload
    pc.utf8_lpad(words, options=match)  # E: no-matching-overload


def test_kernel_inputs_remain_required():
    words = pa.array(["2024"])
    parse = pc.StrptimeOptions("%Y", "s")
    ts = assert_type(pc.strptime(words, options=parse), pa.TimestampArray)
    assert_type(pc.strptime(words[0], options={"format": "%Y", "unit": "s"}), pa.TimestampScalar)
    assert_type(pc.assume_timezone(ts, options={"timezone": "UTC"}), pa.TimestampArray)
    assert_type(pc.partition_nth_indices(words, options={"pivot": 0}), pa.UInt64Array)
    assert_type(
        pc.select_k_unstable(words, options=pc.SelectKOptions(1, [("x", "ascending")])),
        pa.UInt64Array,
    )
    lists = pa.array([[1, 2]], pa.list_(pa.int32()))
    assert_type(pc.list_slice(lists, options={"start": 0}), pa.ListArray[Any])
    maps = pa.array([[("a", 1)]], pa.map_(pa.string(), pa.int32()))
    assert_type(
        pc.map_lookup(maps, options={"query_key": "a", "occurrence": "first"}), pa.Array[Any]
    )
    assert_type(pc.struct_field(pc.field("row"), options={"indices": 0}), pc.Expression)
    pc.strptime(options=parse)  # E: no-matching-overload
    pc.strptime(words, "%Y", "s", options=parse)  # E: no-matching-overload
    pc.strptime(words, options=None)  # E: no-matching-overload
    pc.select_k_unstable(words, 1, options={"sort_keys": []})  # E: no-matching-overload


def test_options_for_lookup_and_defaulted_fields():
    words = pa.array(["b", "a"])
    lookup = {"value_set": words}
    assert_type(pc.is_in(words, options=lookup), pa.BooleanArray)
    assert_type(pc.index_in(words[0], options=lookup), pa.Int32Scalar)
    assert_type(pc.index_in(pc.field("x"), options=lookup), pc.Expression)
    assert_type(pc.count(words, options={"mode": "all"}), pa.Int64Scalar)
    assert_type(pc.sum(pa.array([1]), options={"min_count": 2}), pa.Int64Scalar)
    assert_type(pc.make_struct(words, options={"field_names": ["x"]}), pa.StructArray)
    assert_type(pc.array_take(words, [1], options={"boundscheck": True}), pa.StringArray)
    assert_type(pc.rank(words, tiebreaker="dense", options=None), pa.UInt64Array)
    assert_type(
        pc.run_end_encode(words, options={"run_end_type": pa.int16()}),
        pa.RunEndEncodedArray[lib.Int16Type, lib.StringType],
    )
    pc.index_in(words, words, options=lookup)  # E: no-matching-overload
    pc.is_in(words, skip_nulls=False, options=lookup)  # E: no-matching-overload
    pc.count(words, "all", options=pc.CountOptions())  # E: invalid-argument-type
    pc.rank(words, tiebreaker="dense", options={})  # E: invalid-argument-type
    pc.make_struct(words, field_names=["x"], options={})  # E: no-matching-overload
    pc.array_take(words, options={"boundscheck": True})  # E: no-matching-overload
