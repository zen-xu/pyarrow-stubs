import pyarrow.dataset as ds

from typing_extensions import assert_type


def test_parquet_scan_options():
    ds.ParquetFragmentScanOptions(use_buffered_stream=False)
    ds.ParquetFragmentScanOptions(False)  # E: too-many-positional-arguments


def test_parquet_write_options():
    options = ds.ParquetFileFormat().make_write_options(compression="snappy")
    assert_type(options, ds.ParquetFileWriteOptions)
