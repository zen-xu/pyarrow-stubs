import pyarrow.csv as csv


def test_read_options():
    csv.ReadOptions(use_threads=True)
    csv.ReadOptions(True)  # E: too-many-positional-arguments


def test_parse_options():
    csv.ParseOptions(delimiter=",")
    csv.ParseOptions(",")  # E: too-many-positional-arguments


def test_convert_options():
    csv.ConvertOptions(check_utf8=True)
    csv.ConvertOptions(True)  # E: too-many-positional-arguments


def test_write_options():
    csv.WriteOptions(include_header=True)
    csv.WriteOptions(True)  # E: too-many-positional-arguments
