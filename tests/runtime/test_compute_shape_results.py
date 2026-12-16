import pyarrow as pa
import pyarrow.compute as pc
import pytest


def test_quantile_selects_or_interpolates_observations():
    values = pa.array([1, 4], pa.int16())
    chunks = pa.chunked_array([[1.0], [4.0]], type=pa.float32())
    lower = pc.quantile(values, options=pc.QuantileOptions([0.25, 0.75], interpolation="lower"))
    assert isinstance(lower, pa.Int16Array)
    assert lower.to_pylist() == [1, 1]
    higher = pc.quantile(values[0], interpolation="higher")
    assert isinstance(higher, pa.Int16Array)
    assert higher.to_pylist() == [1]
    nearest = pc.quantile(chunks, options={"q": 0.75, "interpolation": "nearest"})
    assert isinstance(nearest, pa.FloatArray)
    assert nearest.to_pylist() == [4.0]
    midpoint = pc.quantile(chunks, interpolation="midpoint")
    assert isinstance(midpoint, pa.DoubleArray)
    assert midpoint.to_pylist() == [2.5]
    with pytest.raises(TypeError, match="both an 'options' argument"):
        pc.quantile(values, 0.5, options={})  # ty: ignore[no-matching-overload]


def test_filter_chunked_mask_and_tabular_data():
    values = pa.array(["first", "second", "third"])
    mask = pa.chunked_array([[True, None], [False]])
    options = pc.FilterOptions("emit_null")
    for function in (pc.array_filter, pc.filter):
        selected = function(values, mask, options=options)
        assert isinstance(selected, pa.ChunkedArray)
        assert selected.to_pylist() == ["first", None]
        with pytest.raises(TypeError, match="both an 'options' argument"):
            function(values, mask, "drop", options=options)  # ty: ignore[no-matching-overload]

    table = pa.table({"word": values})
    batch = table.to_batches()[0]
    selected_table = pc.filter(table, mask, options={"null_selection_behavior": "emit_null"})
    assert isinstance(selected_table, pa.Table)
    assert selected_table.to_pydict() == {"word": ["first", None]}
    selected_batch = pc.filter(batch, mask)
    assert isinstance(selected_batch, pa.RecordBatch)
    assert selected_batch.to_pydict() == {"word": ["first"]}
    with pytest.raises(pa.ArrowTypeError):
        pc.array_filter(table, mask)  # ty: ignore[no-matching-overload]


def test_substring_kernels_preserve_chunking_and_offset_width():
    words = pa.chunked_array([["bAa"], [None]])
    large = pa.chunked_array([[b"bAa"], [None]], type=pa.large_binary())
    options = pc.MatchSubstringOptions("a", ignore_case=True)
    for function, expected in (
        (pc.count_substring, 2),
        (pc.count_substring_regex, 2),
        (pc.find_substring, 1),
        (pc.find_substring_regex, 1),
    ):
        narrow = function(words, options=options)
        assert isinstance(narrow, pa.ChunkedArray)
        assert narrow.type == pa.int32()
        assert narrow.to_pylist() == [expected, None]
        wide = function(large, options={"pattern": b"a", "ignore_case": True})
        assert isinstance(wide, pa.ChunkedArray)
        assert wide.type == pa.int64()
        assert wide.to_pylist() == [expected, None]
        with pytest.raises(TypeError, match="both an 'options' argument"):
            function(words, "a", options=options)  # ty: ignore[no-matching-overload]
