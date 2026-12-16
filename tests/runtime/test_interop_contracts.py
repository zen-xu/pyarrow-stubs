# ruff: noqa: N802 -- Arrow Java method names
from typing import Self

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.jvm as jvm

from pyarrow import _compute, pandas_compat
from typing_extensions import assert_type


# Adapt real in-process memory to the Arrow Java interfaces without starting a JVM.
class _ArrowBuf:
    def __init__(self, data: bytearray):
        self.buffer = pa.py_buffer(data)
        self.references = 1

    def getReferenceManager(self) -> Self:
        return self

    def retain(self) -> None:
        self.references += 1

    def release(self) -> bool:
        self.references -= 1
        return self.references == 0

    def memoryAddress(self) -> int:
        return self.buffer.address

    def capacity(self) -> int:
        return self.buffer.size


class _BooleanType:
    def isComplex(self) -> bool:
        return False

    def getTypeID(self) -> Self:
        return self

    def toString(self) -> str:
        return "Bool"


class _EmptyMetadata:
    def isEmpty(self) -> bool:
        return True

    def entrySet(self) -> tuple[()]:
        return ()


class _Field:
    def getName(self) -> str:
        return "active"

    def getType(self) -> _BooleanType:
        return _BooleanType()

    def isNullable(self) -> bool:
        return True

    def getMetadata(self) -> _EmptyMetadata:
        return _EmptyMetadata()


class _Schema:
    def getFields(self) -> list[_Field]:
        return [_Field()]

    def getCustomMetadata(self) -> _EmptyMetadata:
        return _EmptyMetadata()


class _BooleanVector:
    def __init__(self):
        self.validity = _ArrowBuf(bytearray([0b101]))
        self.values = _ArrowBuf(bytearray([0b001]))

    def getField(self) -> _Field:
        return _Field()

    def getBuffers(self, clear: bool) -> list[_ArrowBuf]:
        assert not clear
        return [self.validity, self.values]

    def getValueCount(self) -> int:
        return 3

    def getNullCount(self) -> int:
        return 1


class _Root:
    def __init__(self):
        self.vector = _BooleanVector()

    def getSchema(self) -> _Schema:
        return _Schema()

    def getVector(self, name: str) -> _BooleanVector:
        assert name == "active"
        return self.vector


def test_jvm_memory_sharing():
    data = bytearray(b"abc")
    source = _ArrowBuf(data)
    buf = assert_type(jvm.jvm_buffer(source), pa.Buffer)
    assert source.references == 2
    data[0] = ord("z")
    assert buf.to_pybytes() == b"zbc"
    del buf
    assert source.references == 1


def test_jvm_boolean_vector():
    root = _Root()
    field = assert_type(jvm.field(root.vector.getField()), pa.Field)
    assert field == pa.field("active", pa.bool_())
    schema = assert_type(jvm.schema(root.getSchema()), pa.Schema)
    assert schema == pa.schema([field])
    array = assert_type(jvm.array(root.vector), pa.Array)
    assert array.to_pylist() == [True, None, False]
    batch = assert_type(jvm.record_batch(root), pa.RecordBatch)
    assert batch.schema == schema
    assert batch.column(0).equals(array)


def test_meta_function_dispatch():
    function = pc.get_function("cast")
    assert isinstance(function, _compute.MetaFunction)
    assert function.kind == "meta"
    assert assert_type(function.kernels, list[pc.Kernel]) == []
    result = function.call([pa.array([1, None])], pc.CastOptions.safe(pa.float64()))
    assert result.equals(pa.array([1.0, None]))


def test_pandas_logical_type_map():
    mapping = assert_type(
        pandas_compat.get_pandas_logical_type_map(), dict[str, str | type[np.generic]]
    )
    assert mapping["date"] == "datetime64[D]"
    assert mapping["integer"] is np.int64
    assert mapping["decimal"] is np.object_
