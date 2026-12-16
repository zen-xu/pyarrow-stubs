from __future__ import annotations

from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.jvm as jvm

from pyarrow import _compute, pandas_compat
from typing_extensions import assert_type


def test_jvm_conversions():
    def convert(root: jvm._VectorSchemaRoot):
        vector = root.getVector("active")
        buf = next(iter(vector.getBuffers(False)))
        assert_type(jvm.jvm_buffer(jvm_buf=buf), pa.Buffer)
        assert_type(jvm.field(jvm_field=vector.getField()), pa.Field)
        assert_type(jvm.schema(jvm_schema=root.getSchema()), pa.Schema)
        assert_type(jvm.array(jvm_array=vector), pa.Array)
        assert_type(jvm.record_batch(jvm_vector_schema_root=root), pa.RecordBatch)
        jvm.schema(vector)  # E: invalid-argument-type
        jvm.array(root)  # E: invalid-argument-type
        jvm.record_batch(root.getSchema())  # E: invalid-argument-type

    jvm.jvm_buffer(b"data")  # E: invalid-argument-type
    jvm.field(pa.field("active", pa.bool_()))  # E: invalid-argument-type


def test_meta_function():
    function = pc.get_function("cast")
    if isinstance(function, _compute.MetaFunction):
        assert_type(function.kind, Literal["meta"])
        assert_type(function.kernels, list[pc.Kernel])
        assert_type(function.num_kernels, int)
        function.call([pa.array([1])], pc.CastOptions.safe(pa.float64()))


def test_pandas_logical_types():
    mapping = pandas_compat.get_pandas_logical_type_map()
    assert_type(mapping, dict[str, str | type[np.generic]])
    mapping[1]  # E: invalid-argument-type
