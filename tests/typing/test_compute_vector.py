from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc

from pyarrow import lib
from typing_extensions import assert_type


def test_categorizations_and_multiplexing():
    xs = pa.array([1.0, float("nan"), None])
    x = xs[0]
    col = pc.field("x")
    assert_type(pc.is_finite(xs), pa.BooleanArray)
    assert_type(pc.is_finite(x), pa.BooleanScalar)
    assert_type(pc.is_inf(xs), pa.BooleanArray)
    assert_type(pc.is_nan(col), pc.Expression)
    assert_type(pc.is_null(xs, nan_is_null=True), pa.BooleanArray)
    assert_type(pc.is_null(x), pa.BooleanScalar)
    assert_type(pc.is_valid(xs), pa.BooleanArray)
    assert_type(pc.true_unless_null(col), pc.Expression)
    assert_type(pc.fill_null(xs, 0.0), pa.DoubleArray)
    assert_type(pc.fill_null(x, 0.0), pa.DoubleScalar)
    assert_type(pc.fill_null(x, xs), pa.DoubleArray)
    assert_type(pc.coalesce(xs, xs), pa.DoubleArray)
    flags = pa.array([True, False, True])
    assert_type(pc.if_else(flags, xs, xs), pa.DoubleArray)
    assert_type(pc.if_else(col > 0, xs, 0.0), pc.Expression)
    conds = pc.make_struct(flags, field_names=["c0"])
    assert_type(conds, pa.StructArray)
    assert_type(pc.case_when(conds, xs, xs), pa.DoubleArray)
    assert_type(pc.case_when(col, xs), pc.Expression)
    indices = pa.array([0, 1, 0])
    assert_type(pc.choose(indices, xs, xs), pa.DoubleArray)
    assert_type(pc.choose(col, xs, xs), pc.Expression)
    assert_type(pc.random(10, initializer=42), pa.DoubleArray)
    pc.is_finite(pa.array(["a"]))  # E: no-matching-overload
    pc.random("ten")  # E: invalid-argument-type


def test_if_else_and_struct_field_numeric_inputs():
    arr = pa.array([1, 2, 3])
    mask = pc.greater(arr, pa.scalar(1))
    filled = pc.if_else(mask, arr, pa.scalar(1))
    assert_type(filled, pa.Int64Array)
    pc.divide(arr, filled)
    assert_type(pc.if_else(mask, pa.scalar(1), arr), pa.Int64Array)

    counts = pc.value_counts(arr).field("counts")
    assert_type(counts, pa.Array[Any])
    pc.sum(counts)

    chunks = pa.chunked_array([[1, 2], [3]])
    flags = pa.chunked_array([[True, False], [True]])
    assert_type(pc.if_else(flags, arr, arr[0]), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.if_else(mask, chunks, arr[0]), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.if_else(True, arr[0], chunks), pa.ChunkedArray[pa.Int64Scalar])

    words = pa.array(["a", "b", "c"])
    selected = pc.if_else(mask, words, words[0])
    assert_type(selected, pa.Array[pa.StringScalar])
    assert_type(pc.if_else(False, words[0], words), pa.Array[pa.StringScalar])
    pc.sum(selected)  # E: no-matching-overload


def test_if_else_generic_conditions():
    arr = pa.array([1, 2, 3])
    one = pa.scalar(1)

    def unchunked(mask: pa.Array[pa.BooleanScalar]) -> None:
        assert_type(pc.if_else(mask, arr, arr), pa.Int64Array)
        assert_type(pc.if_else(mask, arr, one), pa.Int64Array)
        assert_type(pc.if_else(mask, one, arr), pa.Int64Array)
        pc.sum(pc.if_else(mask, arr, arr))
        pc.divide(arr, pc.if_else(mask, arr, one))

    def possibly_chunked(mask: pc.BooleanArray) -> None:
        assert_type(pc.if_else(mask, arr, arr), pa.Int64Array | pa.ChunkedArray[pa.Int64Scalar])
        assert_type(pc.if_else(mask, arr, one), pa.Int64Array | pa.ChunkedArray[pa.Int64Scalar])
        assert_type(pc.if_else(mask, one, arr), pa.Int64Array | pa.ChunkedArray[pa.Int64Scalar])
        pc.sum(pc.if_else(mask, arr, arr))
        pc.divide(arr, pc.if_else(mask, one, arr))
        words = pa.array(["a", "b", "c"])
        pc.sum(pc.if_else(mask, words, words[0]))  # E: no-matching-overload


def test_cumulative_and_pairwise():
    xs = pa.array([1, 2, 3])
    chunks = pa.chunked_array([[1, 2], [3]])
    col = pc.field("x")
    assert_type(pc.cumulative_sum(xs, skip_nulls=True), pa.Int64Array)
    assert_type(pc.cumulative_sum_checked(xs, pa.scalar(0)), pa.Int64Array)
    assert_type(pc.cumulative_prod(xs), pa.Int64Array)
    assert_type(pc.cumulative_prod_checked(col), pc.Expression)
    assert_type(pc.cumulative_max(xs), pa.Int64Array)
    assert_type(pc.cumulative_min(xs), pa.Int64Array)
    assert_type(pc.cumulative_mean(xs), pa.DoubleArray)
    assert_type(pc.cumulative_mean(chunks), pa.ChunkedArray[pa.DoubleScalar])
    assert_type(pc.cumulative_mean(col), pc.Expression)
    assert_type(pc.pairwise_diff(xs, period=2), pa.Int64Array)
    assert_type(pc.pairwise_diff_checked(col), pc.Expression)
    pc.cumulative_sum(pa.array(["a"]))  # E: no-matching-overload


def test_associative_selections_and_sorting():
    words = pa.array(["b", "a", None, "b"])
    chunks = pa.chunked_array([["b", "a"], ["b"]])
    table = pa.table({"k": [2, 1], "v": ["b", "a"]})
    batch = table.to_batches()[0]
    col = pc.field("k")
    encoded = pc.dictionary_encode(words, null_encoding="encode")
    assert_type(encoded, pa.DictionaryArray[lib.Int32Type, lib.StringType])
    assert_type(pc.dictionary_encode(encoded), pa.DictionaryArray[lib.Int32Type, lib.StringType])
    assert_type(
        pc.dictionary_encode(chunks),
        pa.ChunkedArray[pa.DictionaryScalar[lib.Int32Type, lib.StringType]],
    )
    assert_type(pc.unique(words), pa.StringArray)
    assert_type(pc.unique(chunks), pa.Array[pa.StringScalar])
    assert_type(pc.value_counts(words), pa.StructArray)
    assert_type(pc.value_counts(col), pc.Expression)

    mask = pa.array([True, False, True, False])
    assert_type(pc.array_filter(words, mask, null_selection_behavior="emit_null"), pa.StringArray)
    assert_type(pc.array_take(words, [1, 0], boundscheck=False), pa.StringArray)
    assert_type(pc.drop_null(words), pa.StringArray)
    assert_type(pc.take(words, pa.array([0, 1], pa.uint8())), pa.StringArray)
    assert_type(pc.take(table, [1, 0]), pa.Table)
    assert_type(pc.take(batch, [0]), pa.RecordBatch)
    assert_type(pc.take(col, [0]), pc.Expression)
    assert_type(pc.indices_nonzero(pa.array([0, 1, 2])), pa.UInt64Array)
    assert_type(
        pc.array_sort_indices(words, "descending", null_placement="at_start"), pa.UInt64Array
    )
    assert_type(pc.partition_nth_indices(words, 2), pa.UInt64Array)
    assert_type(
        pc.rank(words, "ascending", null_placement=None, tiebreaker="dense"), pa.UInt64Array
    )
    assert_type(pc.rank_normal(words, "ascending", null_placement="at_end"), pa.DoubleArray)
    assert_type(pc.rank_quantile(words, "ascending", null_placement="at_start"), pa.DoubleArray)
    assert_type(pc.select_k_unstable(words, 2, [("k", "ascending")]), pa.UInt64Array)
    assert_type(pc.top_k_unstable(words, 2, null_placements="at_start"), pa.UInt64Array)
    assert_type(
        pc.bottom_k_unstable(table, 1, sort_keys=["k"], null_placements="at_end"), pa.UInt64Array
    )
    assert_type(
        pc.search_sorted(pa.array([1, 2, 3]), pa.array([2, 4]), side="right"), pa.UInt64Array
    )
    assert_type(pc.search_sorted(pa.array([1, 2, 3]), pa.scalar(2)), pa.UInt64Scalar)
    assert_type(
        pc.inverse_permutation(pa.array([2, 0, 1]), max_index=2, output_type=pa.int32()),
        pa.Array[pa.Scalar[lib.Int32Type]],
    )
    assert_type(pc.scatter(pa.array(["a", "b"]), pa.array([1, 0]), max_index=2), pa.StringArray)
    assert_type(pc.is_in(words, value_set=pa.array(["a", "b"]), skip_nulls=True), pa.BooleanArray)
    assert_type(pc.is_in(words[0], value_set=chunks), pa.BooleanScalar)
    assert_type(pc.is_in(col, value_set=words), pc.Expression)
    assert_type(pc.index_in(words, value_set=pa.array(["a", "b"])), pa.Int32Array)
    assert_type(pc.index_in(words[0], value_set=chunks), pa.Int32Scalar)
    assert_type(pc.index_in(col, value_set=words), pc.Expression)
    options = pc.SetLookupOptions(words)
    pc.is_in(words, words, options=options)  # E: no-matching-overload
    pc.index_in(words, words, options=options)  # E: no-matching-overload
    assert_type(pc.sort_indices(table, [("k", "descending")], null_placement=None), pa.UInt64Array)
    assert_type(pc.sort_indices(col, [("k", "ascending")]), pc.Expression)
    pc.rank(words, tiebreaker="average")  # E: invalid-argument-type
    pc.top_k_unstable(words, "2")  # E: invalid-argument-type
    pc.array_filter(words, mask, null_selection_behavior="keep")  # E: no-matching-overload


def test_structural_and_fill_transforms():
    lists = pa.array([[1, 2], [3]], pa.list_(pa.int32()))
    large_lists = pa.array([[1, 2]], pa.large_list(pa.int32()))
    col = pc.field("items")
    assert_type(pc.list_value_length(lists), pa.Int32Array)
    assert_type(pc.list_value_length(large_lists), pa.Int64Array)
    assert_type(pc.list_value_length(col), pc.Expression)
    assert_type(pc.list_element(lists, 0), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(pc.list_element(lists[0], 0), pa.Scalar[lib.Int32Type])
    assert_type(pc.list_flatten(lists), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(pc.list_flatten(lists, recursive=True), pa.Array[Any])
    assert_type(pc.list_parent_indices(lists), pa.Int64Array)
    assert_type(pc.list_slice(lists, 0, 1), pa.ListArray[Any])

    maps = pa.array([[("a", 1)]], pa.map_(pa.string(), pa.int32()))
    assert_type(pc.map_lookup(maps, "a", "first"), pa.Array[pa.Scalar[lib.Int32Type]])
    assert_type(pc.map_lookup(maps[0], "a", "all"), pa.ListScalar[lib.Int32Type])
    assert_type(pc.map_lookup(col, "a", "last"), pc.Expression)

    structs = pc.make_struct(pa.array([1, 2]), pa.array(["a", "b"]), field_names=["id", "name"])
    assert_type(structs, pa.StructArray)
    assert_type(pc.make_struct(pa.scalar(1), field_names=["id"]), pa.StructScalar)
    assert_type(pc.struct_field(structs, "id"), pa.Array[Any])
    assert_type(pc.struct_field(structs[0], [0]), pa.Scalar[Any])
    assert_type(pc.struct_field(col, "id"), pc.Expression)

    xs = pa.array([1, None, 3])
    assert_type(pc.fill_null_forward(xs), pa.Int64Array)
    assert_type(pc.fill_null_backward(xs), pa.Int64Array)
    assert_type(pc.replace_with_mask(xs, [False, True, False], pa.array([2])), pa.Int64Array)
    pc.map_lookup(maps, "a", "any")  # E: no-matching-overload


def test_mixed_numeric_selection_and_floor():
    i = pa.array([1, 2, 3])
    i8 = pa.array([1, 2, 3], pa.int8())
    u8 = pa.array([1, 2, 3], pa.uint8())
    f = pa.array([1.5, 2.5, 3.5])
    f32 = pa.array([1.5, 2.5, 3.5], pa.float32())
    m = pa.array([True, False, True])
    c = pa.chunked_array([[True, False], [True]])
    k = pa.chunked_array([[1, 2], [3]])
    j = pa.array([0, 1, 0])
    cond = pa.StructArray.from_arrays([m], names=["flag"])
    words = pa.array(["a", "b", "c"])

    assert_type(pc.if_else(m, i, 1), pa.Int64Array)
    assert_type(pc.if_else(m, 1, i), pa.Int64Array)
    assert_type(pc.if_else(m, i, None), pa.Int64Array)
    assert_type(pc.if_else(m, i, [1, 2, 3]), pa.Int64Array)
    assert_type(pc.if_else(m, 1, 2), pa.Int64Array)
    assert_type(pc.if_else(m, i[0], i[1]), pa.Int64Array)
    assert_type(pc.if_else(True, i[0], i[1]), pa.Int64Scalar)
    assert_type(pc.if_else(c, i, 1), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.if_else(c, 1, 2), pa.ChunkedArray[pa.Int64Scalar])
    assert_type(pc.if_else(m, i8, 1), pa.Array[pc.SignedIntegerScalar])
    assert_type(pc.if_else(m, k, 1), pa.ChunkedArray[pc.SignedIntegerScalar])
    assert_type(pc.if_else(m, 1, k), pa.ChunkedArray[pc.SignedIntegerScalar])
    assert_type(pc.if_else(m, words, "x"), pa.Array[pc.StringScalar])
    assert_type(pc.if_else(m, i, f[0]), pa.DoubleArray)
    assert_type(pc.if_else(m, f, 1.5), pa.DoubleArray)
    assert_type(pc.if_else(m, f32, 1.5), pa.DoubleArray)
    assert_type(pc.if_else(c, i, f[0]), pa.ChunkedArray[pc.FloatScalar])
    assert_type(pc.if_else(c, f32, 1.5), pa.ChunkedArray[pa.DoubleScalar])
    pc.floor(pc.if_else(m, f, 1.5))
    pc.floor(pc.if_else(m, f32, 1.5))
    pc.floor(pc.if_else(m, i, f[0]))
    pc.floor(pc.if_else(c, i, f[0]))
    pc.sum(pc.if_else(m, i8, i))
    pc.sum(pc.if_else(m, i8, u8))

    assert_type(pc.case_when(cond, i, i[0]), pa.Int64Array)
    assert_type(pc.choose(j, i, 1), pa.Int64Array)
    assert_type(pc.choose(0, 1, 2), pa.Int64Scalar)
    assert_type(pc.coalesce(i, i, k), pc.ScalarOrArray[pc.SignedIntegerScalar])
    assert_type(pc.max_element_wise(i8[0], i8[1]), pa.Int8Scalar)
    pc.bit_wise_not(pc.max_element_wise(i8[0], i8[1]))
    pc.sum(pc.max_element_wise(i[0], i[1], i))
    pc.sum(pc.min_element_wise(i, k))
    pc.floor(pc.coalesce(f, f[0]))
    pc.floor(pc.case_when(cond, f, f[0]))
    pc.floor(pc.choose(j, f, f[0]))

    pc.if_else(m, i, "bad")  # E: no-matching-overload
    pc.if_else(m, i, ["bad"])  # E: no-matching-overload
    pc.inverse_permutation(u8)  # E: no-matching-overload
    pc.floor(i + 1)  # E: no-matching-overload
    pc.floor(pc.if_else(m, i, 1))  # E: no-matching-overload
    pc.sum(pc.if_else(m, words, words[0]))  # E: no-matching-overload
    _wrong_scalar: pa.DoubleScalar = pc.max_element_wise(i8[0], i8[1])  # E: invalid-assignment
    d32 = pa.array([pa.scalar(1, pa.date32()).as_py()], pa.date32())
    assert_type(d32 - d32, pa.DurationArray[Literal["s"]])
    pc.bit_wise_not(d32 - d32)  # E: no-matching-overload
