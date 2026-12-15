from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.csv as csv


def test_read_options():
    options = csv.ReadOptions(
        use_threads=False,
        block_size=4096,
        skip_rows=2,
        skip_rows_after_names=1,
        column_names=["id", "date"],
        autogenerate_column_names=False,
        encoding="latin1",
    )
    assert_type(options.use_threads, bool)
    assert_type(options.block_size, int)
    assert_type(options.skip_rows, int)
    assert_type(options.skip_rows_after_names, int)
    assert_type(options.column_names, list[str])
    assert_type(options.autogenerate_column_names, bool)
    assert_type(options.encoding, str)
    assert_type(options.validate(), None)
    assert_type(options.equals(csv.ReadOptions()), bool)
    csv.ReadOptions(True)  # E: too-many-positional-arguments
    csv.ReadOptions(column_names=[1])  # E: invalid-argument-type


def test_parse_options():
    def skip_comments(row: csv.InvalidRow) -> Literal["skip", "error"]:
        assert_type(row.expected_columns, int)
        assert_type(row.actual_columns, int)
        assert_type(row.number, int | None)
        assert_type(row.text, str)
        return "skip" if row.text.startswith("#") else "error"

    row = csv.InvalidRow(2, 1, None, "# note")
    assert_type(row[3], str)
    options = csv.ParseOptions(
        delimiter=";",
        quote_char=False,
        double_quote=False,
        escape_char="\\",
        newlines_in_values=True,
        ignore_empty_lines=True,
        invalid_row_handler=skip_comments,
    )
    assert_type(options.delimiter, str)
    assert_type(options.quote_char, str | Literal[False])
    assert_type(options.escape_char, str | Literal[False])
    assert_type(options.double_quote, bool)
    assert_type(options.newlines_in_values, bool)
    assert_type(options.ignore_empty_lines, bool)
    assert_type(
        options.invalid_row_handler, Callable[[csv.InvalidRow], Literal["skip", "error"]] | None
    )
    assert_type(options.validate(), None)
    assert_type(options.equals(csv.ParseOptions()), bool)
    csv.ParseOptions(",")  # E: too-many-positional-arguments
    csv.ParseOptions(quote_char=True)  # E: invalid-argument-type
    csv.ParseOptions(invalid_row_handler=lambda row: "drop")  # E: invalid-argument-type
    csv.InvalidRow(2, 1, "unknown", "# note")  # E: invalid-argument-type


def test_convert_options():
    options = csv.ConvertOptions(
        check_utf8=True,
        column_types={"id": pa.int32(), "date": "date32"},
        default_column_type=pa.string(),
        null_values=["NA"],
        true_values=["Y"],
        false_values=["N"],
        decimal_point=",",
        strings_can_be_null=True,
        quoted_strings_can_be_null=False,
        include_columns=["id", "date"],
        include_missing_columns=True,
        auto_dict_encode=True,
        auto_dict_max_cardinality=32,
        timestamp_parsers=[csv.ISO8601, "%m/%d/%Y"],
    )
    assert_type(options.check_utf8, bool)
    assert_type(options.column_types, dict[str, pa.DataType])
    assert_type(options.default_column_type, pa.DataType | None)
    assert_type(options.null_values, list[str])
    assert_type(options.true_values, list[str])
    assert_type(options.false_values, list[str])
    assert_type(options.decimal_point, str)
    assert_type(options.strings_can_be_null, bool)
    assert_type(options.quoted_strings_can_be_null, bool)
    assert_type(options.include_columns, list[str])
    assert_type(options.include_missing_columns, bool)
    assert_type(options.auto_dict_encode, bool)
    assert_type(options.auto_dict_max_cardinality, int)
    schema = pa.schema([("date", pa.date32())])
    other = csv.ConvertOptions(column_types=schema, timestamp_parsers=options.timestamp_parsers)
    assert_type(options.equals(other), bool)
    assert_type(options.validate(), None)
    csv.ConvertOptions(True)  # E: too-many-positional-arguments
    csv.ConvertOptions(column_types={"id": int})  # E: invalid-argument-type
    csv.ConvertOptions(timestamp_parsers=[pa.timestamp("s")])  # E: invalid-argument-type


def test_write_options():
    options = csv.WriteOptions(
        include_header=False,
        batch_size=256,
        delimiter=";",
        quoting_style="all_valid",
        eol="\r\n",
        null_string="NULL",
        quoting_header="needed",
    )
    assert_type(options.include_header, bool)
    assert_type(options.batch_size, int)
    assert_type(options.delimiter, str)
    assert_type(options.quoting_style, Literal["needed", "all_valid", "none"])
    assert_type(options.eol, str)
    assert_type(options.null_string, str)
    assert_type(options.quoting_header, Literal["needed", "all_valid", "none"])
    assert_type(options.validate(), None)
    csv.WriteOptions(True)  # E: too-many-positional-arguments
    csv.WriteOptions(quoting_style="always")  # E: invalid-argument-type
    csv.WriteOptions(quoting_header="always")  # E: invalid-argument-type


def test_read_csv():
    source = pa.py_buffer(b"id;name\n1;apple\n")
    read = csv.ReadOptions(use_threads=False)
    parse = csv.ParseOptions(delimiter=";")
    convert = csv.ConvertOptions(column_types={"id": pa.int64()})
    assert_type(csv.read_csv(source, read, parse, convert, pa.default_memory_pool()), pa.Table)
    assert_type(csv.read_csv(Path("data.csv"), parse_options=parse), pa.Table)
    reader = csv.open_csv(pa.BufferReader(source), read, parse, convert)
    assert_type(reader, csv.CSVStreamingReader)
    assert_type(reader.schema, pa.Schema)
    assert_type(reader.read_next_batch(), pa.RecordBatch)
    assert_type(reader.read_all(), pa.Table)
    csv.read_csv(source, convert_options=parse)  # E: invalid-argument-type
    csv.open_csv(source, read_options=convert)  # E: invalid-argument-type


def test_write_csv():
    table = pa.table({"id": [1, 2]})
    batch = table.to_batches()[0]
    options = csv.WriteOptions(include_header=False)
    assert_type(csv.write_csv(table, BytesIO(), options), None)
    assert_type(csv.write_csv(batch, Path("data.csv"), memory_pool=pa.default_memory_pool()), None)
    sink = pa.BufferOutputStream()
    with csv.CSVWriter(sink, table.schema, write_options=options) as writer:
        assert_type(writer, csv.CSVWriter)
        writer.write_batch(batch)
        assert_type(writer.write_table(table), None)
        writer.write_batch(table)  # E: invalid-argument-type
    csv.CSVWriter(sink, table.schema, options)  # E: too-many-positional-arguments
    csv.write_csv(table.column(0), sink)  # E: invalid-argument-type
