from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.feather as feather

    from pyarrow import _feather


def test_feather_dataset():
    dataset = feather.FeatherDataset(
        [Path("one.feather"), Path("two.feather")], validate_schema=True
    )
    assert_type(dataset.validate_schema, bool)
    table = dataset.read_table(columns=["id"])
    assert_type(table, pa.Table)
    assert_type(dataset.schema, pa.Schema)
    assert_type(dataset.validate_schemas(dataset.paths[0], table), None)
    assert_type(dataset.read_pandas(columns=[0], use_threads=False), pd.DataFrame)
    dataset.validate_schemas("bad.feather", table.schema)  # E: invalid-argument-type
    dataset.read_table(columns=["id", 0])  # E: invalid-argument-type


def test_feather_readers():
    source = Path("data.feather")
    assert_type(feather.read_table(source, columns=[1, 0], memory_map=True), pa.Table)
    frame = feather.read_feather(
        source, columns=("id", "name"), use_threads=False, date_as_object=True
    )
    assert_type(frame, pd.DataFrame)
    assert_type(feather.read_table(pa.BufferReader(b"data"), columns=["name"]), pa.Table)
    feather.read_feather(source, columns=[1, "name"])  # E: invalid-argument-type
    feather.read_table(source, columns=[1.5])  # E: invalid-argument-type
    try:
        feather.read_table(source)
    except feather.FeatherError as exc:
        assert_type(exc, _feather.FeatherError)


def test_write_feather():
    frame = pd.DataFrame({"id": [1, 2]})
    table = pa.Table.from_pandas(frame)
    assert_type(feather.check_chunked_overflow("id", table.column("id")), None)
    assert_type(feather.write_feather(frame, BytesIO(), version=1), None)
    assert_type(
        feather.write_feather(
            table, pa.BufferOutputStream(), compression="zstd", compression_level=3, chunksize=512
        ),
        None,
    )
    feather.write_feather(table, "data.feather", version=3)  # E: invalid-argument-type
    feather.write_feather(table, "data.feather", compression="gzip")  # E: invalid-argument-type
    feather.check_chunked_overflow("id", table)  # E: invalid-argument-type


def test_native_feather_reader():
    table = pa.table({"name": ["apple"], "id": [1]})
    sink = pa.BufferOutputStream()
    assert_type(_feather.write_feather(table, sink, compression="lz4", version=2), None)
    reader = _feather.FeatherReader(sink.getvalue(), use_memory_map=False, use_threads=True)
    assert_type(reader.version, int)
    assert_type(reader.read(), pa.Table)
    assert_type(reader.read_indices([1]), pa.Table)
    assert_type(reader.read_names(["id"]), pa.Table)
    reader.read_names([0])  # E: invalid-argument-type
    reader.read_indices(["name"])  # E: invalid-argument-type
    _feather.write_feather(table.schema, sink)  # E: invalid-argument-type
