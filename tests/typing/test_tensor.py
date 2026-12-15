from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from typing_extensions import assert_type


if TYPE_CHECKING:
    from sparse import COO


def test_dense_tensor():
    arr = np.arange(6, dtype=np.int32).reshape(2, 3)
    tensor = pa.Tensor.from_numpy(arr, dim_names=["rows", "cols"])
    assert_type(tensor, pa.Tensor)
    assert_type(tensor.to_numpy(), np.ndarray)
    assert_type(tensor.equals(tensor), bool)
    assert_type(tensor.dim_name(0), str)
    assert_type(tensor.dim_names, list[str])
    assert_type(tensor.is_mutable, bool)
    assert_type(tensor.is_contiguous, bool)
    assert_type(tensor.ndim, int)
    assert_type(tensor.size, int)
    assert_type(tensor.shape, tuple[int, ...])
    assert_type(tensor.strides, tuple[int, ...])
    assert_type(pa.Tensor.from_dlpack(tensor, copy=False), pa.Tensor)
    assert_type(tensor.__dlpack__(max_version=(1, 0), copy=False), Any)
    assert_type(tensor.__dlpack_device__(), tuple[int, int])
    tensor.equals(arr)  # E: invalid-argument-type
    tensor.dim_name("rows")  # E: invalid-argument-type


def test_sparse_coo_tensor():
    dense = np.eye(3)
    tensor = pa.Tensor.from_numpy(dense)
    coo = pa.SparseCOOTensor.from_dense_numpy(dense, dim_names=["r", "c"])
    assert_type(coo, pa.SparseCOOTensor)
    assert_type(pa.SparseCOOTensor.from_tensor(tensor), pa.SparseCOOTensor)
    assert_type(pa.SparseCOOTensor.from_numpy(dense, dense, (3, 3)), pa.SparseCOOTensor)
    assert_type(pa.SparseCOOTensor.from_scipy(coo_matrix(dense)), pa.SparseCOOTensor)
    pydata = coo.to_pydata_sparse()
    assert_type(pydata, COO)
    assert_type(pa.SparseCOOTensor.from_pydata_sparse(pydata), pa.SparseCOOTensor)
    assert_type(coo.to_numpy(), tuple[np.ndarray, np.ndarray])
    assert_type(coo.to_scipy(), coo_matrix)
    assert_type(coo.to_tensor(), pa.Tensor)
    assert_type(coo.equals(coo), bool)
    assert_type(coo.is_mutable, bool)
    assert_type(coo.ndim, int)
    assert_type(coo.size, int)
    assert_type(coo.shape, tuple[int, ...])
    assert_type(coo.dim_name(0), str)
    assert_type(coo.dim_names, list[str])
    assert_type(coo.non_zero_length, int)
    assert_type(coo.has_canonical_format, bool)
    coo.equals(tensor)  # E: invalid-argument-type


def test_sparse_csr_csc_and_csf():
    dense = np.eye(3)
    tensor = pa.Tensor.from_numpy(dense)

    csr = pa.SparseCSRMatrix.from_dense_numpy(dense)
    assert_type(csr, pa.SparseCSRMatrix)
    assert_type(pa.SparseCSRMatrix.from_tensor(tensor), pa.SparseCSRMatrix)
    assert_type(pa.SparseCSRMatrix.from_scipy(csr_matrix(dense)), pa.SparseCSRMatrix)
    assert_type(csr.to_numpy(), tuple[np.ndarray, np.ndarray, np.ndarray])
    assert_type(csr.to_scipy(), csr_matrix)
    assert_type(csr.to_tensor(), pa.Tensor)
    assert_type(csr.size, int)
    assert_type(csr.non_zero_length, int)

    csc = pa.SparseCSCMatrix.from_dense_numpy(dense)
    assert_type(csc, pa.SparseCSCMatrix)
    assert_type(pa.SparseCSCMatrix.from_tensor(tensor), pa.SparseCSCMatrix)
    assert_type(pa.SparseCSCMatrix.from_scipy(csc_matrix(dense)), pa.SparseCSCMatrix)
    assert_type(csc.to_numpy(), tuple[np.ndarray, np.ndarray, np.ndarray])
    assert_type(csc.to_scipy(), csc_matrix)
    assert_type(csc.to_tensor(), pa.Tensor)
    assert_type(csc.size, int)

    csf = pa.SparseCSFTensor.from_dense_numpy(dense)
    assert_type(csf, pa.SparseCSFTensor)
    assert_type(pa.SparseCSFTensor.from_tensor(tensor), pa.SparseCSFTensor)
    assert_type(csf.to_numpy(), tuple[np.ndarray, np.ndarray, np.ndarray])
    assert_type(csf.to_tensor(), pa.Tensor)
    assert_type(csf.size, int)
    assert_type(csf.non_zero_length, int)

    pa.SparseCSRMatrix.from_scipy(csc_matrix(dense))  # E: invalid-argument-type
    pa.SparseCSCMatrix.from_scipy(csr_matrix(dense))  # E: invalid-argument-type
