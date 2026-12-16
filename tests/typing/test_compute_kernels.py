from datetime import date

import pyarrow as pa
import pyarrow.compute as pc

from pyarrow import lib
from typing_extensions import assert_type


def test_hyperbolic_functions():
    xs = pa.array([1.0, 2.0], type=pa.float32())
    x = pa.scalar(0.5)
    col = pc.field("x")
    assert_type(pc.acosh(xs), pa.FloatArray)
    assert_type(pc.acosh_checked(pa.array([2])), pa.DoubleArray)
    assert_type(pc.asinh(x), pa.DoubleScalar)
    assert_type(pc.atanh(col), pc.Expression)
    assert_type(pc.atanh_checked(xs), pa.FloatArray)
    assert_type(pc.cosh(pa.scalar(1)), pa.DoubleScalar)
    assert_type(pc.sinh(xs), pa.FloatArray)
    assert_type(pc.tanh(1.5), pa.DoubleScalar)
    assert_type(pc.expm1(pa.chunked_array([[1]])), pa.ChunkedArray[pa.DoubleScalar])
    pc.acosh(pa.array(["abc"]))  # E: no-matching-overload


def test_aggregations():
    xs = pa.array([1, 2, 3, 4])
    assert_type(pc.skew(xs, biased=False, skip_nulls=False), pa.DoubleScalar)
    assert_type(pc.kurtosis(xs, options=pc.SkewOptions(min_count=4)), pa.DoubleScalar)
    assert_type(pc.skew(pc.field("x")), pc.Expression)
    assert_type(pc.winsorize(xs, 0.1, 0.9), pa.Int64Array)
    assert_type(pc.winsorize(xs, options=pc.WinsorizeOptions(0.1, 0.9)), pa.Int64Array)
    pc.winsorize(xs, 0.1)  # E: no-matching-overload
    pc.skew(xs, options=pc.TakeOptions())  # E: no-matching-overload


def test_pivot_wider():
    keys = pa.array(["x", "y"])
    values = pa.array([1, 2])
    assert_type(pc.pivot_wider(keys, values, ["x", "y"]), pa.StructScalar)
    opts = pc.PivotWiderOptions(["x"])
    assert_type(pc.pivot_wider(keys, values, options=opts), pa.StructScalar)
    assert_type(pc.pivot_wider(pc.field("k"), pc.field("v"), ["x"]), pc.Expression)
    pc.pivot_wider(keys, values, ["x"], unexpected_key_behavior="keep")  # E: no-matching-overload


def test_string_kernels():
    strings = pa.array(["one", "two"])
    pattern = r"(?P<word>\w+)"
    assert_type(pc.extract_regex_span(strings, pattern), pa.StructArray)
    opts = pc.ExtractRegexSpanOptions(pattern)
    assert_type(pc.extract_regex_span(strings[0], options=opts), pa.StructScalar)
    assert_type(pc.extract_regex_span(pc.field("x"), pattern), pc.Expression)
    assert_type(pc.utf8_normalize(strings, "NFKC"), pa.StringArray)
    assert_type(pc.utf8_normalize("a", options=pc.Utf8NormalizeOptions("NFD")), pa.StringScalar)
    assert_type(pc.utf8_normalize(pc.field("x"), "NFC"), pc.Expression)
    pc.utf8_normalize(strings, "utf8")  # E: no-matching-overload
    pc.extract_regex_span(strings, pattern, options=opts)  # E: no-matching-overload


def test_iso_calendar():
    days = pa.array([date(2024, 12, 31)])
    assert_type(pc.iso_calendar(days), pa.StructArray)
    assert_type(pc.iso_calendar(days[0]), pa.StructScalar)
    assert_type(pc.iso_calendar(pc.field("date")), pc.Expression)
    assert_type(pc.iso_calendar(pa.chunked_array([days])), pa.ChunkedArray[pa.StructScalar])
    pc.iso_calendar(pa.scalar(1, type=pa.time32("s")))  # E: no-matching-overload


def test_set_lookup_binary():
    xs = pa.array([1, 2])
    assert_type(pc.index_in_meta_binary(xs[0], xs), pa.Int32Scalar)
    assert_type(pc.index_in_meta_binary(xs, xs), pa.Int32Array)
    assert_type(pc.is_in_meta_binary(xs[0], xs), pa.BooleanScalar)
    assert_type(pc.is_in_meta_binary(xs, xs), pa.BooleanArray)
    assert_type(
        pc.is_in_meta_binary(pa.chunked_array([[1]]), xs), pa.ChunkedArray[pa.BooleanScalar]
    )
    assert_type(pc.index_in_meta_binary(pc.field("x"), pc.field("y")), pc.Expression)
    pc.is_in_meta_binary(xs, xs, skip_nulls=True)  # E: no-matching-overload


def test_decoding_preserves_values():
    xs = pa.array(["a", "b"])
    assert_type(
        pc.dictionary_decode(pc.dictionary_encode(xs)), pa.Array[pa.Scalar[lib.StringType]]
    )
    encoded = pc.run_end_encode(xs)
    assert_type(encoded, pa.RunEndEncodedArray[lib.Int32Type, lib.StringType])
    assert_type(pc.run_end_decode(encoded), pa.Array[pa.Scalar[lib.StringType]])
    assert_type(
        pc.run_end_encode(xs, pa.int16()), pa.RunEndEncodedArray[lib.Int16Type, lib.StringType]
    )
    opts = pc.RunEndEncodeOptions(pa.int64())
    assert_type(
        pc.run_end_encode(xs, options=opts), pa.RunEndEncodedArray[lib.Int64Type, lib.StringType]
    )
    assert_type(pc.RunEndEncodeOptions(), pc.RunEndEncodeOptions[lib.Int32Type])
    pc.RunEndEncodeOptions(pa.float32())  # E: invalid-argument-type
    chunks = pa.chunked_array([[1], [2]])
    assert_type(
        pc.run_end_decode(pc.run_end_encode(chunks)), pa.ChunkedArray[pa.Scalar[lib.Int64Type]]
    )
    assert_type(pc.run_end_encode(pc.field("x")), pc.Expression)
    pc.run_end_encode(xs, pa.float32())  # E: no-matching-overload
    pc.run_end_decode(xs)  # E: no-matching-overload


def test_keyword_boundaries():
    xs = pa.array([" a"])
    assert_type(pc.take(data=xs, indices=[0], boundscheck=False), pa.StringArray)
    assert_type(pc.ascii_ltrim_whitespace(xs), pa.StringArray)
    pc.take(xs, [0], options=pc.TakeOptions())  # E: no-matching-overload
    pc.ascii_ltrim_whitespace(xs, options=pc.TrimOptions(" "))  # E: no-matching-overload
    pc.ArraySortOptions("ascending", "at_end")  # E: too-many-positional-arguments
    pc.TakeOptions(False)  # E: too-many-positional-arguments
    assert_type(pc.Expression.from_substrait(message=b"data"), pc.Expression)
    pc.Expression.from_substrait(b"data", buffer=b"data")  # E: unknown-argument
