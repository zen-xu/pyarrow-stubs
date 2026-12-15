import pyarrow as pa

from typing_extensions import assert_type


def test_chunked_array():
    arr = pa.chunked_array([[1, None], [3]])
    assert_type(arr, pa.ChunkedArray[pa.Int64Scalar])
    assert_type(arr[0], pa.Int64Scalar)
    assert_type(arr.chunk(0), pa.Array[pa.Int64Scalar])
    assert_type(arr.chunks, list[pa.Array[pa.Int64Scalar]])
    assert_type(arr.combine_chunks(), pa.Array[pa.Int64Scalar])


def test_chunked_array_string():
    arr = pa.chunked_array([["a"], ["b", None]])
    assert_type(arr, pa.ChunkedArray[pa.StringScalar])
    assert_type(next(iter(arr)), pa.StringScalar)
