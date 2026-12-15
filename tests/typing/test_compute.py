import pyarrow as pa
import pyarrow.compute as pc

from typing_extensions import assert_type


def test_reductions():
    flags = pa.array([True, None, False])
    xs = pa.array([1, 2, None], type=pa.int32())
    chunks = pa.chunked_array([[1], [2, None]])
    opts = pc.ScalarAggregateOptions(skip_nulls=False)
    assert_type(pc.all(flags, options=opts), pa.BooleanScalar)
    assert_type(pc.any(flags[0]), pa.BooleanScalar)
    assert_type(pc.approximate_median(xs), pa.DoubleScalar)
    assert_type(pc.count(chunks, mode="only_null"), pa.Int64Scalar)
    assert_type(pc.count_distinct(xs, options=pc.CountOptions("all")), pa.Int64Scalar)
    assert_type(pc.first(xs, min_count=2), pa.Int32Scalar)
    assert_type(pc.last(xs), pa.Int32Scalar)
    assert_type(pc.min(xs), pa.Int32Scalar)
    assert_type(pc.max(xs), pa.Int32Scalar)
    assert_type(pc.first_last(chunks), pa.StructScalar)
    assert_type(pc.min_max(xs), pa.StructScalar)
    assert_type(pc.index(xs, 2, start=0, end=2), pa.Int64Scalar)
    assert_type(pc.mean(xs), pa.DoubleScalar)
    assert_type(pc.mean(pa.array([1.5])), pa.DoubleScalar)
    assert_type(pc.mode(xs, n=2), pa.StructArray)
    assert_type(pc.product(xs, options=opts), pa.Int64Scalar)
    assert_type(pc.sum(xs), pa.Int64Scalar)
    assert_type(pc.sum(flags), pa.UInt64Scalar)
    assert_type(pc.sum(pa.array([1], type=pa.uint16())), pa.UInt64Scalar)
    assert_type(pc.product(pa.array([1.5], type=pa.float32())), pa.DoubleScalar)
    assert_type(pc.quantile(xs, [0.1, 0.9]), pa.DoubleArray)
    assert_type(pc.stddev(xs, ddof=1), pa.DoubleScalar)
    assert_type(pc.tdigest(xs, [0.1, 0.9], delta=50), pa.DoubleArray)
    assert_type(pc.variance(xs, options=pc.VarianceOptions(ddof=1)), pa.DoubleScalar)
    pc.count(xs, mode="valid")  # E: invalid-argument-type
    pc.all(xs)  # E: invalid-argument-type
    pc.sum(pa.array(["a"]))  # E: no-matching-overload
    pc.quantile(xs, interpolation="invalid")  # E: invalid-argument-type


def test_arithmetic_and_broadcasting():
    xs = pa.array([1, 2])
    x = xs[0]
    ys = pa.array([1.5, 2.5])
    y = ys[0]
    col = pc.field("x")
    assert_type(pc.abs(xs), pa.Int64Array)
    assert_type(pc.abs_checked(x), pa.Int64Scalar)
    assert_type(pc.add(xs, x), pa.Int64Array)
    assert_type(pc.add_checked(x, xs), pa.Int64Array)
    assert_type(pc.subtract(xs, xs), pa.Int64Array)
    assert_type(pc.subtract_checked(col, 1), pc.Expression)
    assert_type(pc.multiply(2, xs), pa.Int64Array)
    assert_type(pc.multiply_checked(x, x), pa.Int64Scalar)
    assert_type(pc.divide(ys, y), pa.DoubleArray)
    assert_type(pc.divide_checked(y, ys), pa.DoubleArray)
    assert_type(pc.modulo(xs, x), pa.Int64Array)
    assert_type(pc.modulo_checked(x, xs), pa.Int64Array)
    assert_type(pc.remainder(ys, y), pa.DoubleArray)
    assert_type(pc.remainder_checked(col, 2), pc.Expression)
    assert_type(pc.exp(xs), pa.DoubleArray)
    assert_type(pc.exp(x), pa.DoubleScalar)
    assert_type(pc.exp(ys), pa.DoubleArray)
    assert_type(pc.exp(y), pa.DoubleScalar)
    assert_type(pc.negate(y), pa.DoubleScalar)
    assert_type(pc.negate_checked(xs), pa.Int64Array)
    assert_type(pc.power(xs, x), pa.Int64Array)
    assert_type(pc.power_checked(x, xs), pa.Int64Array)
    assert_type(pc.sign(x), pa.Int8Scalar | pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.sqrt(xs), pc.FloatArray)
    assert_type(pc.sqrt_checked(y), pc.FloatScalar)
    assert_type(pc.add(col, col), pc.Expression)
    assert_type(pc.abs(col), pc.Expression)
    pc.add(xs, "text")  # E: no-matching-overload
    pc.negate(pa.array(["a"]))  # E: no-matching-overload


def test_bitwise_and_rounding():
    xs = pa.array([1, 2])
    x = xs[0]
    assert_type(pc.bit_wise_and(xs, 1), pa.Int64Array)
    assert_type(pc.bit_wise_not(xs), pa.Int64Array)
    assert_type(pc.bit_wise_or(x, x), pa.Int64Scalar)
    assert_type(pc.bit_wise_xor(xs, xs), pa.Int64Array)
    assert_type(pc.shift_left(xs, x), pa.Int64Array)
    assert_type(pc.shift_left_checked(xs, 2), pa.Int64Array)
    assert_type(pc.shift_right(x, xs), pa.Int64Array)
    assert_type(pc.shift_right_checked(pc.field("x"), x), pc.Expression)
    ys = pa.array([1.25, 2.5])
    assert_type(pc.ceil(ys), pa.DoubleArray)
    assert_type(pc.floor(ys[0]), pa.DoubleScalar)
    assert_type(pc.trunc(pc.field("x")), pc.Expression)
    assert_type(pc.round(ys, 1, "half_to_even"), pa.DoubleArray)
    assert_type(pc.round_binary(ys, 2, "down"), pa.DoubleArray)
    assert_type(pc.round_to_multiple(ys[0], 0.25), pa.DoubleScalar)
    pc.bit_wise_not(ys)  # E: no-matching-overload
    pc.bit_wise_or(ys, 1)  # E: no-matching-overload
    pc.round(ys, round_mode="even")  # E: no-matching-overload


def test_logarithms_and_trigonometry():
    xs = pa.array([0.25, 0.5])
    x = xs[0]
    col = pc.field("ratio")
    assert_type(pc.ln(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(
        pc.ln_checked(xs), pa.NumericArray[pa.FloatScalar] | pa.NumericArray[pa.DoubleScalar]
    )
    assert_type(pc.log10(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.log10_checked(col), pc.Expression)
    assert_type(pc.log1p(col), pc.Expression)
    assert_type(pc.log1p_checked(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.log2(col), pc.Expression)
    assert_type(pc.log2_checked(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.logb(xs, x), pa.NumericArray[pa.FloatScalar] | pa.NumericArray[pa.DoubleScalar])
    assert_type(pc.logb_checked(col, 2), pc.Expression)
    assert_type(pc.acos(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.acos_checked(col), pc.Expression)
    assert_type(pc.asin(col), pc.Expression)
    assert_type(pc.asin_checked(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.atan(col), pc.Expression)
    assert_type(pc.atan2(x, x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.hypot(x, x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(
        pc.hypot(xs, xs), pa.NumericArray[pa.FloatScalar] | pa.NumericArray[pa.DoubleScalar]
    )
    assert_type(pc.hypot(col, 1.0), pc.Expression)
    assert_type(pc.cos(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.cos_checked(col), pc.Expression)
    assert_type(pc.sin(col), pc.Expression)
    assert_type(pc.sin_checked(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.tan(x), pa.FloatScalar | pa.DoubleScalar)
    assert_type(pc.tan_checked(col), pc.Expression)
    pc.logb(xs, "base")  # E: no-matching-overload


def test_comparisons_and_boolean_logic():
    xs = pa.array([1, 2])
    x = xs[0]
    col = pc.field("x")
    assert_type(pc.equal(xs, x), pa.BooleanArray)
    assert_type(pc.not_equal(x, x), pa.BooleanScalar)
    assert_type(pc.greater(x, xs), pa.BooleanArray)
    assert_type(pc.greater_equal(xs, xs), pa.BooleanArray)
    assert_type(pc.less(col, x), pc.Expression)
    assert_type(pc.less_equal(col, col), pc.Expression)
    assert_type(pc.max_element_wise(xs, xs, skip_nulls=False), pa.Int64Array)
    assert_type(pc.min_element_wise(x, x), pa.Int64Scalar)
    flags = pa.array([True, None])
    flag = flags[0]
    assert_type(pc.and_(flag, flag), pa.BooleanScalar)
    assert_type(pc.and_kleene(flags, flag), pa.BooleanArray)
    assert_type(pc.and_not(flag, flags), pa.BooleanArray)
    assert_type(pc.and_not_kleene(flags, flags), pa.BooleanArray)
    assert_type(pc.or_(flags, flags), pa.BooleanArray)
    assert_type(pc.or_kleene(col, col), pc.Expression)
    assert_type(pc.xor(flag, flag), pa.BooleanScalar)
    assert_type(pc.invert(flags), pa.BooleanArray)
    pc.invert(xs)  # E: no-matching-overload
