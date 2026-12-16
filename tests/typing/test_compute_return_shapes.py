import pyarrow as pa
import pyarrow.compute as pc

from typing_extensions import assert_type


def test_quantile_interpolation():
    values = pa.array([1, 3], type=pa.int16())
    chunks = pa.chunked_array([[1], [3]])
    options = pc.QuantileOptions(0.25, interpolation="lower")
    assert_type(pc.quantile(values, interpolation="lower"), pa.Int16Array)
    assert_type(pc.quantile(values, [0.25, 0.75], interpolation="higher"), pa.Int16Array)
    assert_type(pc.quantile(values[0], interpolation="nearest"), pa.Array[pa.Int16Scalar])
    assert_type(pc.quantile(chunks, interpolation="lower"), pa.Array[pa.Int64Scalar])
    assert_type(pc.quantile(chunks, interpolation="midpoint"), pa.DoubleArray)
    assert_type(pc.quantile(values, options=options), pa.Int16Array | pa.DoubleArray)
    assert_type(
        pc.quantile(chunks, options={"interpolation": "nearest"}),
        pa.Array[pa.Int64Scalar] | pa.DoubleArray,
    )
    assert_type(pc.quantile(pc.field("x"), options=options), pc.Expression)
    assert_type(pc.quantile(pc.field("x"), interpolation="higher"), pc.Expression)
    pc.quantile(values, 0.5, options=options)  # E: no-matching-overload
    pc.quantile(chunks, skip_nulls=True, options={})  # E: no-matching-overload
    pc.quantile(values, interpolation="lower", options={})  # E: no-matching-overload
    pc.quantile(pa.array([1.0], pa.float16()))  # E: no-matching-overload


def test_filter_chunking_and_tabular_inputs():
    values = pa.array(["first", "second", "third"])
    chunks = pa.chunked_array([["first"], ["second", "third"]])
    mask = pa.chunked_array([[True, None], [False]])
    table = pa.table({"word": values})
    batch = table.to_batches()[0]
    options = pc.FilterOptions("emit_null")
    assert_type(pc.array_filter(values, mask), pa.ChunkedArray[pa.StringScalar])
    assert_type(pc.array_filter(values, mask, options=options), pa.ChunkedArray[pa.StringScalar])
    assert_type(pc.array_filter(chunks, mask, options={}), pa.ChunkedArray[pa.StringScalar])
    assert_type(pc.filter(chunks, [True, None, False]), pa.ChunkedArray[pa.StringScalar])
    assert_type(pc.filter(values, mask, options={}), pa.ChunkedArray[pa.StringScalar])
    assert_type(pc.filter(values, (True, False, False), options=options), pa.StringArray)
    assert_type(pc.filter(table, mask, "emit_null"), pa.Table)
    assert_type(pc.filter(batch, mask, options=options), pa.RecordBatch)
    assert_type(pc.filter(pc.field("word"), pc.field("flag"), options={}), pc.Expression)
    assert_type(pc.array_filter(pc.field("word"), pc.field("flag")), pc.Expression)
    pc.array_filter(table, mask)  # E: no-matching-overload
    pc.array_filter(batch, mask, options={})  # E: no-matching-overload
    pc.array_filter(values, mask, "drop", options=options)  # E: no-matching-overload
    pc.filter(table, mask, null_selection_behavior="drop", options={})  # E: no-matching-overload
    pc.filter(batch, values)  # E: no-matching-overload
    pc.filter(pc.field("word"), mask)  # E: no-matching-overload


def test_substring_offsets_and_clones():
    words = pa.chunked_array([["Ab"], ["a"]])
    large = pa.chunked_array([[b"Ab"], [b"a"]], type=pa.large_binary())
    options = pc.MatchSubstringOptions("a", ignore_case=True)
    assert_type(pc.count_substring(words, "a"), pa.ChunkedArray[pa.Int32Scalar])
    assert_type(pc.count_substring(large, options=options), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.count_substring_regex(large, b"a"), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(
        pc.find_substring(words, options={"pattern": "a"}), pa.ChunkedArray[pa.Int32Scalar]
    )
    assert_type(pc.find_substring_regex(large, options=options), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.count_substring(large[0], options=options), pa.Int64Scalar)
    assert_type(pc.find_substring(large.combine_chunks(), b"a"), pa.Int64Array)
    assert_type(pc.count_substring(pa.scalar(b"Ab", pa.binary(2)), b"b"), pa.Int32Scalar)
    assert_type(pc.find_substring_regex(pc.field("x"), options=options), pc.Expression)
    pc.count_substring(words)  # E: no-matching-overload
    pc.count_substring(large, "a", options=options)  # E: no-matching-overload
    pc.count_substring_regex(words, ignore_case=False, options={})  # E: no-matching-overload
    pc.find_substring(words, pattern="a", options={})  # E: no-matching-overload
    pc.find_substring_regex(words, options=pc.FilterOptions())  # E: no-matching-overload
