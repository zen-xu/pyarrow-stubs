from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import pytest

from typing_extensions import assert_type


if TYPE_CHECKING:
    from pyarrow import lib


def test_iso_calendar_result_shapes():
    days = pa.array([date(2024, 12, 31), None], type=pa.date32())
    expected = {"iso_year": 2025, "iso_week": 1, "iso_day_of_week": 2}

    scalar = assert_type(pc.iso_calendar(days[0]), pa.StructScalar)
    assert isinstance(scalar, pa.StructScalar)
    assert scalar.as_py() == expected

    result = assert_type(pc.iso_calendar(days), pa.StructArray)
    assert isinstance(result, pa.StructArray)
    rows = assert_type(result.to_pylist(), list[dict[str, object] | None])
    assert rows == [expected, None]
    assert result.tolist() == rows

    chunks = pc.iso_calendar(pa.chunked_array([days, days]))
    if TYPE_CHECKING:
        assert_type(chunks, pa.ChunkedArray[pa.StructScalar])
    assert isinstance(chunks, pa.ChunkedArray)
    assert chunks.type == result.type
    assert chunks.to_pylist() == [expected, None] * 2

    expr = assert_type(pc.iso_calendar(pc.field("day")), pc.Expression)
    assert isinstance(expr, pc.Expression)
    source = ds.dataset(pa.table({"day": days}))
    assert source.to_table(columns={"iso": expr}).to_pylist() == [{"iso": expected}, {"iso": None}]


def test_run_end_encoding_preserves_value_type():
    values = pa.array(["a", "a", None, None, "b"])
    default = pc.run_end_encode(values)
    narrow = pc.run_end_encode(values, pa.int16())
    wide = pc.run_end_encode(values, options=pc.RunEndEncodeOptions(pa.int64()))
    if TYPE_CHECKING:
        assert_type(default, pa.RunEndEncodedArray[lib.Int32Type, lib.StringType])
        assert_type(narrow, pa.RunEndEncodedArray[lib.Int16Type, lib.StringType])
        assert_type(wide, pa.RunEndEncodedArray[lib.Int64Type, lib.StringType])

    for encoded, width in ((default, pa.int32()), (narrow, pa.int16()), (wide, pa.int64())):
        assert isinstance(encoded, pa.RunEndEncodedArray)
        assert encoded.run_ends.type == width
        assert encoded.run_ends.to_pylist() == [2, 4, 5]
        assert encoded.values.equals(pa.array(["a", None, "b"]))
        decoded = pc.run_end_decode(encoded)
        assert isinstance(decoded, pa.StringArray)
        assert decoded.equals(values)


def test_take_preserves_container_and_null_indices():
    words = pa.array(["a", "b"])
    indices = pa.array([1, None, 0, 1], type=pa.uint8())
    table = pa.table({"word": words})
    expected = ["b", None, "a", "b"]

    result = assert_type(pc.take(data=words, indices=indices), pa.StringArray)
    assert isinstance(result, pa.StringArray)
    assert result.to_pylist() == expected

    rows = assert_type(pc.take(table, indices), pa.Table)
    assert isinstance(rows, pa.Table)
    assert rows.to_pydict() == {"word": expected}

    batch = assert_type(pc.take(table.to_batches()[0], indices), pa.RecordBatch)
    assert isinstance(batch, pa.RecordBatch)
    assert batch.to_pydict() == {"word": expected}

    with pytest.raises(pa.ArrowIndexError):
        pc.take(words, [2])


def test_cast_options_control_overflow():
    values = pa.array([128, None])
    with pytest.raises(pa.ArrowInvalid):
        values.cast(pa.int8())

    options = pc.CastOptions(pa.int8(), allow_int_overflow=True)
    result = values.cast(options=options)
    if TYPE_CHECKING:
        assert_type(result, pa.Array[Any])
    assert isinstance(result, pa.Int8Array)
    assert result.to_pylist() == [-128, None]
    assert values.cast(None, None, options).equals(result)


def test_pivot_wider_missing_and_unexpected_keys():
    keys = pa.array(["x", "y"])
    values = pa.array([1, 2])
    options = pc.PivotWiderOptions(["y", "z"])
    result = assert_type(pc.pivot_wider(keys, values, options=options), pa.StructScalar)
    assert isinstance(result, pa.StructScalar)
    assert result.as_py() == {"y": 2, "z": None}
    with pytest.raises(pa.ArrowKeyError):
        pc.pivot_wider(keys, values, ["y", "z"], unexpected_key_behavior="raise")


def test_local_append_stream(tmp_path: Path):
    path = tmp_path / "log"
    path.write_bytes(b"first\n")
    storage = fs.LocalFileSystem()
    with assert_type(storage.open_append_stream(str(path)), pa.NativeFile) as stream:
        assert isinstance(stream, pa.NativeFile)
        stream.write(b"second\n")
    assert path.read_bytes() == b"first\nsecond\n"
