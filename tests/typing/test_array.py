import pyarrow as pa

from typing_extensions import assert_type


def test_array_int():
    assert_type(pa.array([1, 2]), pa.Int64Array)


def test_array_nullable():
    assert_type(pa.array([1, None]), pa.Int64Array)
    assert_type(pa.array(["a", None]), pa.StringArray)


def test_array_explicit_type():
    assert_type(pa.array([1], type=pa.int32()), pa.Int32Array)


def test_array_bool():
    assert_type(pa.array([True, False]), pa.BooleanArray)
    assert_type(pa.array([True, None])[0], pa.BooleanScalar)
