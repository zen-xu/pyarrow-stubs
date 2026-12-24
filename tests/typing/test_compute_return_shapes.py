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


def test_conditional_promotion_boolean_date32_and_map_lookup():
    from datetime import date
    from typing import Literal

    import pyarrow.__lib_pxi.types as lib

    i = pa.array([0, 1], pa.int8())
    u = pa.array([0, 1], pa.uint8())
    f = pa.array([1.5, 2.5], pa.float32())
    w = pa.array(["a", "b"])
    m = pa.array([True, False])
    c = pa.chunked_array([m])
    k = pa.chunked_array([i])
    ku = pa.chunked_array([u])
    kf = pa.chunked_array([f])
    kw = pa.chunked_array([w])
    s = pa.StructArray.from_arrays([m, m], names=["a", "b"])
    cs = pa.chunked_array([s])
    t = pa.array([date(2024, 1, 2), date(2024, 1, 1)], pa.date32())
    mp = pa.MapArray.from_arrays([0, 2, 2], pa.array(["x", "x"]), i)
    cm = pa.chunked_array([mp])

    def _occ() -> Literal["first", "all"]:
        return "all"

    occ = _occ()

    # Boolean priority over int without losing int->Int64 downstream arithmetic
    assert_type(pc.if_else(m, True, False), pa.BooleanArray)
    assert_type(pc.if_else(c, True, False), pa.ChunkedArray[pa.BooleanScalar])
    assert_type(pc.if_else(True, True, False), pa.BooleanScalar)
    assert_type(pc.choose(i, True, False), pa.Array[pa.BooleanScalar])
    assert_type(pc.case_when(s, True, False), pa.Array[pa.BooleanScalar])
    int_res = assert_type(pc.if_else(m, 1, 2), pa.Int64Array)
    pc.sum(int_res)
    pc.divide(int_res, 2)
    pc.multiply(int_res, 2)

    # Same-type precision and bidirectional float/int promotion
    assert_type(pc.if_else(m, i, i), pa.Int8Array)
    assert_type(pc.if_else(c, u, u), pa.ChunkedArray[pa.UInt8Scalar])
    assert_type(pc.if_else(m, k, k), pa.ChunkedArray[pa.Int8Scalar])
    assert_type(pc.if_else(m, ku, ku), pa.ChunkedArray[pa.UInt8Scalar])
    assert_type(pc.if_else(m, kf, kf), pa.ChunkedArray[pa.FloatScalar])
    assert_type(pc.if_else(m, kf, 1.5), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(pc.if_else(True, f[0], 1.5), pa.DoubleScalar)
    assert_type(pc.if_else(True, 1.5, f[0]), pa.DoubleScalar)
    assert_type(pc.if_else(True, None, i[0]), pa.Int8Scalar)
    assert_type(pc.if_else(True, i, 1), pa.Int64Array)
    assert_type(pc.case_when(cs, i, 1), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.choose(0, 1, 2), pa.Int64Scalar)

    # Strings, None, and variadic choose/case_when
    assert_type(pc.if_else(m, w, "x"), pa.Array[pc.StringScalar])
    assert_type(pc.if_else(m, "x", "y"), pa.Array[pc.StringScalar])
    assert_type(pc.if_else(m, None, "x"), pa.Array[pc.StringScalar])
    assert_type(pc.if_else(m, None, 1), pa.Int64Array)
    assert_type(pc.if_else(c, w, "x"), pa.ChunkedArray[pc.StringScalar])
    assert_type(pc.if_else(m, kw, "x"), pa.ChunkedArray[pc.StringScalar])
    assert_type(pc.if_else(True, w, "x"), pa.Array[pc.StringScalar])
    assert_type(pc.choose(i, i, i, 1.5), pa.Array[pc.FloatScalar])
    assert_type(pc.choose(i, w, "x"), pa.Array[pc.StringScalar])
    assert_type(pc.case_when(s, w, w, "x"), pa.Array[pc.StringScalar])

    # Date32 subtraction yields seconds ('s'), not microseconds ('us')
    assert_type((t - t).type.unit, Literal["s"])
    assert_type((t - t[1]).type.unit, Literal["s"])
    assert_type((t[0] - t[1]).type.unit, Literal["s"])
    assert_type((t[0] - pa.chunked_array([t])).type.unit, Literal["s"])
    assert_type((t - pa.chunked_array([t])).type.unit, Literal["s"])
    assert_type((t[0] - t).type.unit, Literal["s"])

    # map_lookup with union occurrence preserves Scalar | ListScalar union
    assert_type(
        pc.map_lookup(mp, "x", occ),
        pa.Array[pa.Scalar[lib.Int8Type]] | pa.Array[pa.ListScalar[lib.Int8Type]],
    )
    assert_type(
        pc.map_lookup(cm, "x", occ),
        pa.ChunkedArray[pa.Scalar[lib.Int8Type]] | pa.ChunkedArray[pa.ListScalar[lib.Int8Type]],
    )
    assert_type(
        pc.map_lookup(mp[0], "x", occ),
        pa.Scalar[lib.Int8Type] | pa.ListScalar[lib.Int8Type],
    )

    # Intentional negative checks
    _bad_bool: pa.Int64Array = pc.if_else(m, True, False)  # E: invalid-assignment
    _chunked_signed = pa.ChunkedArray[pc.SignedIntegerScalar]
    _bad_unsigned: _chunked_signed = pc.if_else(m, ku, ku)  # E: invalid-assignment
    _bad_unit: Literal["us"] = (t - t[1]).type.unit  # E: invalid-assignment
    pc.sum(pc.map_lookup(mp, "x", occ))  # E: no-matching-overload
    pc.bit_wise_not(pc.map_lookup(mp, "x", occ))  # E: no-matching-overload


def test_scalar_cond_if_else_narrowing_bool_none_and_choose_none():
    i = pa.array([0, 1], pa.int8())
    i16 = pa.array([0, 1], pa.int16())
    i64 = pa.array([0, 1], pa.int64())
    u = pa.array([0, 1], pa.uint8())
    u16 = pa.array([0, 1], pa.uint16())
    w = pa.array(["a", "b"])
    b = pa.array([True, False])
    m = pa.array([True, False])
    c = pa.chunked_array([m])
    k = pa.chunked_array([i])

    # Scalar condition with plain arrays: preserve concrete class and only promote to Int64 with basis
    assert_type(pc.if_else(True, i, i), pa.Int8Array)
    assert_type(pc.if_else(True, u, u), pa.UInt8Array)
    assert_type(pc.if_else(True, i, None), pa.Int8Array)
    assert_type(pc.if_else(True, None, i), pa.Int8Array)
    assert_type(pc.if_else(True, u, None), pa.UInt8Array)
    assert_type(pc.if_else(True, None, u), pa.UInt8Array)
    assert_type(pc.if_else(False, i, u), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(False, u, i), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(False, i, i16), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(False, i16, i), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(False, u, u16), pa.Array[pc.UnsignedIntegerScalar])
    assert_type(pc.if_else(False, u16, u), pa.Array[pc.UnsignedIntegerScalar])
    assert_type(pc.if_else(True, i, i[0]), pa.Array[pa.Int8Scalar])
    assert_type(pc.if_else(True, i[0], i), pa.Array[pa.Int8Scalar])
    assert_type(pc.if_else(True, u, u[0]), pa.Array[pa.UInt8Scalar])
    assert_type(pc.if_else(True, u[0], u), pa.Array[pa.UInt8Scalar])
    assert_type(pc.if_else(True, i, u[0]), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(True, u[0], i), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(True, u, i[0]), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(True, i[0], u), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(True, i, 1), pa.Int64Array)
    assert_type(pc.if_else(True, 1, i), pa.Int64Array)
    assert_type(pc.if_else(True, u, 1), pa.Int64Array)
    assert_type(pc.if_else(True, 1, u), pa.Int64Array)
    assert_type(pc.if_else(True, i, i64), pa.Int64Array)
    assert_type(pc.if_else(True, i64, i), pa.Int64Array)
    assert_type(pc.if_else(True, i, i64[0]), pa.Int64Array)
    assert_type(pc.if_else(True, i64[0], i), pa.Int64Array)
    assert_type(pc.if_else(True, i64, i[0]), pa.Int64Array)
    assert_type(pc.if_else(True, i[0], i64), pa.Int64Array)
    assert_type(pc.if_else(True, u, i64[0]), pa.Int64Array)
    assert_type(pc.if_else(True, i64[0], u), pa.Int64Array)

    # bool + None in both directions must not be intercepted by int overloads
    assert_type(pc.if_else(c, True, None), pa.ChunkedArray[pa.BooleanScalar])
    assert_type(pc.if_else(c, None, True), pa.ChunkedArray[pa.BooleanScalar])
    assert_type(pc.if_else(m, True, None), pa.BooleanArray)
    assert_type(pc.if_else(m, None, True), pa.BooleanArray)
    assert_type(pc.if_else(True, True, None), pa.BooleanScalar)
    assert_type(pc.if_else(True, None, True), pa.BooleanScalar)
    assert_type(pc.if_else(True, 1, None), pa.Int64Scalar)
    assert_type(pc.if_else(True, None, 1), pa.Int64Scalar)
    assert_type(pc.if_else(True, b, None), pa.BooleanArray)
    assert_type(pc.if_else(True, None, b), pa.BooleanArray)
    assert_type(pc.if_else(True, b, True), pa.BooleanArray)
    assert_type(pc.if_else(True, True, b), pa.BooleanArray)

    # choose with None accommodates NullScalar without degrading non-None precision
    assert_type(pc.choose(i, i, None), pa.Array[pa.Int8Scalar | pa.NullScalar])
    assert_type(
        pc.choose(i, k, None),
        pa.Array[pa.Int8Scalar | pa.NullScalar] | pa.ChunkedArray[pa.Int8Scalar | pa.NullScalar],
    )
    assert_type(pc.choose(k, i, None), pa.ChunkedArray[pa.Int8Scalar | pa.NullScalar])
    assert_type(pc.choose(k, k, None), pa.ChunkedArray[pa.Int8Scalar | pa.NullScalar])
    assert_type(pc.choose(i, None, None), pa.NullArray)
    assert_type(pc.choose(k, None, None), pa.ChunkedArray[pa.NullScalar])
    assert_type(pc.choose(0, i[0], None), pa.Int8Scalar | pa.NullScalar)
    assert_type(pc.choose(0, None, None), pa.NullScalar)
    assert_type(pc.choose(i, i, i), pa.Int8Array)
    assert_type(pc.choose(k, i, i), pa.ChunkedArray[pa.Int8Scalar])
    assert_type(pc.choose(i, w, w), pa.Array[pa.StringScalar])
    assert_type(pc.choose(k, w, w), pa.ChunkedArray[pa.StringScalar])
    assert_type(pc.choose(k, w, "x"), pa.ChunkedArray[pc.StringScalar])

    # Targeted negative checks
    _bad_same_i64: pa.Int64Array = pc.if_else(True, i, i)  # E: invalid-assignment
    _bad_mixed_i64: pa.Int64Array = pc.if_else(False, i, u)  # E: invalid-assignment
    _bad_mixed_rev_i64: pa.Int64Array = pc.if_else(False, u, i)  # E: invalid-assignment
    _bad_none_left_i64: pa.Int64Array = pc.if_else(True, None, i)  # E: invalid-assignment
    _bad_none_right_i64: pa.Int64Array = pc.if_else(True, i, None)  # E: invalid-assignment
    _bad_scalar_same_i64: pa.Int64Array = pc.if_else(True, i, i[0])  # E: invalid-assignment
    _arr_signed = pa.Array[pc.SignedIntegerScalar]
    _bad_unsigned_signed: _arr_signed = pc.if_else(False, u, u16)  # E: invalid-assignment
    _bad_bool_none_arr: pa.Int64Array = pc.if_else(m, True, None)  # E: invalid-assignment
    _bad_none_bool_arr: pa.Int64Array = pc.if_else(m, None, True)  # E: invalid-assignment
    _chunked_i64 = pa.ChunkedArray[pa.Int64Scalar]
    _bad_bool_none_chunk: _chunked_i64 = pc.if_else(c, True, None)  # E: invalid-assignment
    _bad_none_bool_chunk: _chunked_i64 = pc.if_else(c, None, True)  # E: invalid-assignment
    _bad_bool_none_scalar: pa.Int64Scalar = pc.if_else(True, True, None)  # E: invalid-assignment
    _bad_none_bool_scalar: pa.Int64Scalar = pc.if_else(True, None, True)  # E: invalid-assignment
    _bad_choose_none_arr: pa.Array[pa.Int8Scalar] = pc.choose(i, i, None)  # E: invalid-assignment
    _chunked_i8 = pa.ChunkedArray[pa.Int8Scalar]
    _bad_choose_none_chunk: _chunked_i8 = pc.choose(k, i, None)  # E: invalid-assignment
    _bad_choose_none_scalar: pa.Int8Scalar = pc.choose(0, i[0], None)  # E: invalid-assignment
