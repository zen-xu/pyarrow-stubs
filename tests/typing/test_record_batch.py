from typing import TYPE_CHECKING, Any, Protocol

import pyarrow as pa
import pyarrow.lib as lib

from typing_extensions import CapsuleType, assert_type


if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import pyarrow.compute as pc


def test_record_batch_factories():
    schema = pa.schema([("id", pa.int64()), ("name", pa.string())])
    ids = pa.array([1, 2])
    names = pa.array(["a", "b"])
    assert_type(pa.record_batch({"id": ids, "name": names}, schema=schema), pa.RecordBatch)
    assert_type(pa.record_batch([ids, names], schema), pa.RecordBatch)
    assert_type(
        pa.record_batch([ids, names], names=["id", "name"], metadata={"v": "1"}), pa.RecordBatch
    )
    assert_type(pa.RecordBatch.from_arrays([ids, names], schema=schema), pa.RecordBatch)
    assert_type(
        pa.RecordBatch.from_arrays([ids], names=["id"], metadata={b"k": b"v"}), pa.RecordBatch
    )
    df = pd.DataFrame({"id": [1, 2]})
    assert_type(pa.record_batch(df), pa.RecordBatch)
    assert_type(pa.record_batch(df, pa.schema([("id", pa.int64())])), pa.RecordBatch)
    assert_type(
        pa.RecordBatch.from_pandas(df, preserve_index=False, nthreads=1, columns=["id"]),
        pa.RecordBatch,
    )
    structs = pa.StructArray.from_arrays([ids, names], names=["id", "name"])
    assert_type(pa.RecordBatch.from_struct_array(structs), pa.RecordBatch)
    pa.record_batch([ids, names], schema, schema=schema)  # E: no-matching-overload
    pa.record_batch([ids, names], schema, metadata={"v": "1"})  # E: no-matching-overload
    pa.RecordBatch.from_struct_array(ids)  # E: invalid-argument-type
    pa.RecordBatch.from_arrays([ids], names=[1])  # E: invalid-argument-type


def test_record_batch_properties_and_columns():
    batch = pa.record_batch({"id": [1, 2, 3], "name": ["a", None, "c"]})
    assert_type(batch.schema, pa.Schema)
    assert_type(batch.num_columns, int)
    assert_type(batch.num_rows, int)
    assert_type(batch.nbytes, int)
    assert_type(batch.get_total_buffer_size(), int)
    assert_type(batch.__sizeof__(), int)
    assert_type(batch.is_cpu, bool)
    assert_type(batch.device_type, pa.DeviceAllocationType)
    assert_type(batch.validate(full=True), None)
    assert_type(batch.to_string(show_metadata=True, preview_cols=2), str)
    assert_type(batch.replace_schema_metadata({"src": "test"}), pa.RecordBatch)
    assert_type(batch.equals(batch, check_metadata=True), bool)
    assert_type(batch.add_column(1, "flag", pa.array([True, False, True])), pa.RecordBatch)
    assert_type(batch.append_column("score", pa.array([0.1, 0.2, 0.3])), pa.RecordBatch)
    assert_type(batch.set_column(0, "id", [4, 5, 6]), pa.RecordBatch)
    assert_type(batch.remove_column(0), pa.RecordBatch)
    assert_type(batch.drop_columns(["name"]), pa.RecordBatch)
    assert_type(batch.rename_columns(["k", "v"]), pa.RecordBatch)
    assert_type(batch.rename_columns({"name": "label"}), pa.RecordBatch)
    assert_type(batch.select(["id"]), pa.RecordBatch)
    assert_type(batch.select([0]), pa.RecordBatch)
    assert_type(batch.select(np.array(["id"], dtype=np.str_)), pa.RecordBatch)
    batch.validate(True)  # E: too-many-positional-arguments
    batch.remove_column("id")  # E: invalid-argument-type
    batch.rename_columns({0: "k"})  # E: no-matching-overload


def test_record_batch_selection_and_conversions():
    batch = pa.record_batch({"id": [1, 2, 3], "val": [1.0, 2.0, 3.0]})
    target = pa.schema([("id", pa.int32()), ("val", pa.float32())])
    assert_type(batch.slice(1, 2), pa.RecordBatch)
    assert_type(batch.take([2, 0]), pa.RecordBatch)
    assert_type(
        batch.filter([True, False, True], null_selection_behavior="emit_null"), pa.RecordBatch
    )
    assert_type(batch.filter(pc.field("id") > 1), pa.RecordBatch)
    assert_type(batch.cast(target, safe=False), pa.RecordBatch)
    assert_type(batch.serialize(pa.default_memory_pool()), pa.Buffer)
    assert_type(batch.to_struct_array(), pa.StructArray)
    assert_type(batch.to_tensor(null_to_nan=True, row_major=False), pa.Tensor)
    assert_type(batch.to_pydict(maps_as_pydicts="lossy"), dict[str, list[Any]])
    assert_type(batch.to_pylist(maps_as_pydicts="strict"), list[dict[str, Any]])
    assert_type(batch.to_pandas(), pd.DataFrame)
    assert_type(batch.copy_to(pa.default_cpu_memory_manager()), pa.RecordBatch)
    assert_type(batch.__arrow_c_array__(), tuple[CapsuleType, CapsuleType])
    assert_type(batch.__arrow_c_stream__(), CapsuleType)
    assert_type(batch.__arrow_c_device_array__(), tuple[CapsuleType, CapsuleType])
    assert_type(
        lib.concat_batches([batch, batch], memory_pool=pa.default_memory_pool()), pa.RecordBatch
    )
    lib.concat_batches([pa.table({"id": [1]})])  # E: invalid-argument-type
    batch.cast(pa.int32())  # E: invalid-argument-type
    batch.take(["id"])  # E: invalid-argument-type
    batch.filter([True], "keep")  # E: invalid-argument-type


def test_record_batch_arrow_pycapsule_protocols():
    class ArrowArrayExportable(Protocol):
        def __arrow_c_array__(
            self, requested_schema: object | None = None
        ) -> tuple[object, object]: ...

    class ArrowStreamExportable(Protocol):
        def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

    class ArrowDeviceArrayExportable(Protocol):
        def __arrow_c_device_array__(
            self, requested_schema: object | None = None, **kwargs: Any
        ) -> tuple[object, object]: ...

    def consume_array(data: ArrowArrayExportable) -> None: ...
    def consume_stream(data: ArrowStreamExportable) -> None: ...
    def consume_device_array(data: ArrowDeviceArrayExportable) -> None: ...

    batch = pa.record_batch({"a": [1]})
    consume_array(batch)
    consume_stream(batch)
    consume_device_array(batch)
