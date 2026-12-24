from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as fs

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow._dataset as core
    import pyarrow._dataset_parquet as parquet
    import pyarrow._dataset_parquet_encryption as encryption
    import pyarrow.csv as csv
    import pyarrow.ipc as ipc
    import pyarrow.json as paj
    import pyarrow.parquet as pq
    import pyarrow.parquet.encryption as pe


def test_dataset_sources():
    schema = pa.schema([("year", pa.int64())])
    table = pa.table({"year": [2024, 2025]})
    batch = table.to_batches()[0]
    assert_type(ds.dataset(table), ds.InMemoryDataset)
    assert_type(ds.dataset(batch, schema=schema), ds.InMemoryDataset)
    assert_type(ds.dataset(table.to_reader()), ds.InMemoryDataset)
    assert_type(ds.dataset([batch, table]), ds.InMemoryDataset)
    assert_type(ds.dataset((table,)), ds.InMemoryDataset)
    assert_type(ds.InMemoryDataset(table.to_reader()), ds.InMemoryDataset)
    memory = ds.InMemoryDataset([batch], schema=schema)
    files = ds.dataset(Path("data"), format="parquet", partitioning="hive")
    assert_type(files, ds.FileSystemDataset)
    assert_type(ds.dataset([Path("a"), "b"], format="json"), ds.FileSystemDataset)
    assert_type(ds.dataset([fs.FileInfo("a")], format="orc"), ds.FileSystemDataset)
    assert_type(ds.dataset([memory, files]), ds.UnionDataset)
    assert_type(ds.dataset((memory, memory), schema=schema), ds.UnionDataset)
    union = ds.UnionDataset(schema, [memory, files])
    assert_type(union.children, list[ds.Dataset])
    assert_type(union.replace_schema(schema), ds.UnionDataset)
    ds.dataset(table, format="csv")  # E: invalid-argument-type
    ds.dataset([memory], filesystem=fs.LocalFileSystem())  # E: invalid-argument-type
    ds.dataset("data", format="xml")  # E: invalid-argument-type
    ds.dataset([memory, table])  # E: no-matching-overload
    ds.InMemoryDataset("file.arrow")  # E: invalid-argument-type


def test_dataset_queries():
    data = ds.dataset("logs", partitioning=["year"], ignore_prefixes=[".", "_"])
    year = ds.field("year")
    assert_type(year, ds.Expression)
    assert_type(ds.scalar(2024), ds.Expression)
    recent = year >= 2024
    assert_type(recent, ds.Expression)
    projection = {"year": year, "source": ds.field("__filename")}
    assert_type(data.schema, pa.Schema)
    assert_type(data.partition_expression, ds.Expression)
    assert_type(data.get_fragments(filter=recent), Iterator[ds.Fragment])
    assert_type(data.replace_schema(data.schema), ds.FileSystemDataset)
    assert_type(data.filter(recent), ds.FileSystemDataset)
    assert_type(data.scanner(columns=projection, filter=recent), ds.Scanner)
    assert_type(data.to_batches(columns=projection, batch_size=512), Iterator[pa.RecordBatch])
    assert_type(data.to_table(columns=["year"], filter=recent, use_threads=False), pa.Table)
    assert_type(data.take([0, 2], columns=projection), pa.Table)
    assert_type(data.head(10, columns=projection, cache_metadata=False), pa.Table)
    assert_type(data.count_rows(recent, fragment_readahead=1), int)
    assert_type(data.sort_by([("year", "descending")]), ds.InMemoryDataset)
    data.filter(True)  # E: invalid-argument-type
    data.to_table(columns={"year": "year"})  # E: invalid-argument-type
    data.head("10")  # E: invalid-argument-type
    data.count_rows(columns=["year"])  # E: unknown-argument


def test_dataset_joins():
    left = ds.dataset("events")
    right = ds.dataset("prices")
    joined = left.join(
        right,
        keys=["symbol", "time"],
        right_keys=["ticker", "time"],
        join_type="inner",
        right_suffix="_price",
        coalesce_keys=False,
    )
    assert_type(joined, ds.InMemoryDataset)
    assert_type(
        left.join_asof(right, on="time", by="symbol", right_by="ticker", tolerance=-10),
        ds.InMemoryDataset,
    )
    left.join(right, keys="time", join_type="cross")  # E: invalid-argument-type
    left.join_asof(right, "time", ["symbol"], tolerance="5s")  # E: invalid-argument-type


def test_scanner_construction():
    data = ds.dataset("data")
    pred = ds.field("id") > 5
    scan = ds.Scanner.from_dataset(
        data,
        columns={"key": ds.field("id")},
        filter=pred,
        batch_readahead=2,
        fragment_readahead=1,
        fragment_scan_options=ds.ParquetFragmentScanOptions(),
        memory_pool=pa.default_memory_pool(),
    )
    assert_type(scan, ds.Scanner)
    fragment = next(data.get_fragments())
    assert_type(ds.Scanner.from_fragment(fragment, schema=data.schema, filter=pred), ds.Scanner)
    assert_type(ds.Scanner.from_batches(scan.to_reader(), columns=["key"]), ds.Scanner)
    assert_type(ds.Scanner.from_batches(data.to_batches(), schema=data.schema), ds.Scanner)
    assert_type(
        ds.Scanner.from_batches(data.to_table().to_batches(), schema=data.schema), ds.Scanner
    )
    assert_type(ds.Scanner.from_batches(data.to_table()), ds.Scanner)
    ds.Scanner.from_batches(data.to_batches())  # E: invalid-argument-type
    ds.Scanner.from_dataset(data, ["id"])  # E: too-many-positional-arguments
    ds.Scanner.from_fragment(data)  # E: invalid-argument-type
    core.ScanNodeOptions(data, columns=["id"], filter=pred, require_sequenced_output=True)
    core.ScanNodeOptions(data, implicit_ordering=True)
    core.ScanNodeOptions(data, True)  # E: too-many-positional-arguments
    core.ScanNodeOptions(fragment)  # E: invalid-argument-type


def test_scanner_results():
    scan = ds.dataset("events").scanner(columns=["id"])
    assert_type(scan.dataset_schema, pa.Schema)
    assert_type(scan.projected_schema, pa.Schema)
    assert_type(scan.to_batches(), Iterator[pa.RecordBatch])
    assert_type(scan.to_table(), pa.Table)
    assert_type(scan.take([1, 3]), pa.Table)
    assert_type(scan.head(5), pa.Table)
    assert_type(scan.count_rows(), int)
    assert_type(scan.to_reader(), pa.RecordBatchReader)
    tagged = scan.scan_batches()
    assert_type(tagged, core.TaggedRecordBatchIterator)
    item = next(iter(tagged))
    assert_type(item, ds.TaggedRecordBatch)
    assert_type(item.record_batch, pa.RecordBatch)
    assert_type(item.fragment, ds.Fragment)
    batch, fragment = item
    assert_type(batch, pa.RecordBatch)
    assert_type(fragment, ds.Fragment)
    ds.TaggedRecordBatch(fragment, fragment)  # E: invalid-argument-type
    scan.take(["id"])  # E: invalid-argument-type
    scan.count_rows(filter=ds.scalar(True))  # E: unknown-argument

    def consume(batches: core.RecordBatchIterator[pa.RecordBatch]) -> pa.Table:
        assert_type(next(iter(batches)), pa.RecordBatch)
        return pa.Table.from_batches(list(batches))


def test_filesystem_dataset():
    storage = fs.LocalFileSystem()
    fmt = ds.IpcFileFormat()
    schema = fmt.inspect(Path("part.arrow"), filesystem=storage)
    assert_type(schema, pa.Schema)
    expr = ds.field("year") == 2024
    data = ds.FileSystemDataset.from_paths(
        ["part.arrow"], schema, fmt, storage, partitions=[expr], root_partition=ds.scalar(True)
    )
    assert_type(data, ds.FileSystemDataset)
    assert_type(data.filesystem, fs.FileSystem)
    assert_type(data.partitioning, ds.Partitioning | None)
    assert_type(data.files, list[str])
    assert_type(data.format, ds.FileFormat)
    fragment = data.format.make_fragment("part.arrow", storage, expr, file_size=2048)
    assert_type(fragment, ds.FileFragment)
    assert_type(fragment.open(), pa.NativeFile)
    assert_type(fragment.path, str)
    assert_type(fragment.buffer, pa.Buffer | None)
    assert_type(fragment.filesystem, fs.FileSystem | None)
    assert_type(fragment.format, ds.FileFormat)
    rebuilt = ds.FileSystemDataset([fragment], schema, fmt, storage, root_partition=expr)
    assert_type(rebuilt.format.make_write_options(), ds.FileWriteOptions)
    assert_type(fmt.make_fragment(pa.py_buffer(b"data")), ds.FileFragment)
    assert_type(fmt.inspect(BytesIO()), pa.Schema)
    ds.FileSystemDataset.from_paths(["part.arrow"], schema, fmt)  # E: missing-argument
    ds.FileSystemDataset.from_paths([], format=fmt, filesystem=storage)  # E: missing-argument
    ds.FileSystemDataset.from_paths([], schema, filesystem=storage)  # E: missing-argument
    fmt.make_fragment("part.arrow", storage, file_size="large")  # E: invalid-argument-type


def test_fragment_scans():
    fragment = next(ds.dataset("events").get_fragments())
    assert_type(fragment.physical_schema, pa.Schema)
    assert_type(fragment.partition_expression, ds.Expression)
    projection = {"key": ds.field("id")}
    pred = ds.field("id") > 1
    schema = fragment.physical_schema
    assert_type(fragment.scanner(schema, columns=projection, filter=pred), ds.Scanner)
    assert_type(fragment.to_batches(schema, columns=projection), Iterator[pa.RecordBatch])
    assert_type(fragment.to_table(schema, columns=projection, batch_readahead=2), pa.Table)
    assert_type(fragment.take([0, 1], columns=projection, use_threads=False), pa.Table)
    assert_type(fragment.head(2, columns=projection, filter=pred), pa.Table)
    assert_type(fragment.count_rows(pred, cache_metadata=False), int)
    fragment.to_batches(schema="id")  # E: invalid-argument-type
    fragment.count_rows(columns=["id"])  # E: unknown-argument
    fragment.head(1, filter=False)  # E: invalid-argument-type


def test_partitioning_dispatch():
    schema = pa.schema([("city", pa.dictionary(pa.int8(), pa.string()))])
    values = pa.array(["Paris", "Tokyo"])
    assert_type(ds.partitioning(schema), ds.DirectoryPartitioning)
    assert_type(ds.partitioning(schema, dictionaries={"city": values}), ds.DirectoryPartitioning)
    assert_type(ds.partitioning(schema, flavor="filename"), ds.FilenamePartitioning)
    assert_type(ds.partitioning(schema, flavor="hive"), ds.HivePartitioning)
    assert_type(ds.partitioning(field_names=["year"]), ds.PartitioningFactory)
    assert_type(ds.partitioning(field_names=["year"], flavor="filename"), ds.PartitioningFactory)
    assert_type(ds.partitioning(flavor="hive"), ds.PartitioningFactory)
    assert_type(ds.partitioning(schema, dictionaries="infer"), ds.PartitioningFactory)
    assert_type(
        ds.partitioning(schema, flavor="hive", dictionaries="infer"), ds.PartitioningFactory
    )
    assert_type(
        ds.partitioning(schema, flavor="filename", dictionaries="infer"), ds.PartitioningFactory
    )
    ds.partitioning(schema, field_names=["city"])  # E: no-matching-overload
    ds.partitioning(field_names=["city"], flavor="hive")  # E: invalid-argument-type
    ds.partitioning(schema, flavor="directory")  # E: no-matching-overload
    ds.partitioning(["year"], flavor="filename")  # E: no-matching-overload


def test_partition_schemes():
    schema = pa.schema([("year", pa.int32())])
    directory = ds.DirectoryPartitioning(schema, segment_encoding="none")
    assert_type(directory.schema, pa.Schema)
    assert_type(directory.dictionaries, list[pa.Array[Any] | None])
    assert_type(directory.parse("2024/"), ds.Expression)
    kv: core.KeyValuePartitioning = directory
    assert_type(kv.dictionaries, list[pa.Array[Any] | None])
    hive = ds.HivePartitioning(schema, null_fallback="NA")
    expr = hive.parse("year=2024/")
    assert_type(ds.get_partition_keys(expr), dict[str, Any])
    assert_type(hive.format(expr), tuple[str, str])
    filename = ds.FilenamePartitioning(schema, segment_encoding="uri")
    assert_type(filename.format(filename.parse("2024_part.parquet")), tuple[str, str])
    assert_type(
        ds.DirectoryPartitioning.discover(["year"], infer_dictionary=True), ds.PartitioningFactory
    )
    assert_type(
        ds.HivePartitioning.discover(schema=schema, null_fallback="NA"), ds.PartitioningFactory
    )
    factory = ds.FilenamePartitioning.discover(field_names=["year"], segment_encoding="none")
    assert_type(factory, ds.PartitioningFactory)
    assert_type(factory.type_name, str)
    ds.DirectoryPartitioning(schema, segment_encoding="url")  # E: invalid-argument-type
    ds.HivePartitioning.discover(null_fallback=0)  # E: invalid-argument-type
    filename.format("2024")  # E: invalid-argument-type
    ds.get_partition_keys(hive)  # E: invalid-argument-type


def test_dataset_factories():
    storage = fs.LocalFileSystem()
    selector = fs.FileSelector("logs", recursive=True)
    options = ds.FileSystemFactoryOptions(
        partition_base_dir="logs",
        partitioning=ds.partitioning(flavor="hive"),
        exclude_invalid_files=True,
        selector_ignore_prefixes=["."],
    )
    assert_type(options.partitioning, ds.Partitioning | None)
    assert_type(options.partitioning_factory, ds.PartitioningFactory | None)
    assert_type(options.partition_base_dir, str)
    assert_type(options.exclude_invalid_files, bool)
    assert_type(options.selector_ignore_prefixes, list[str])
    fmt = ds.CsvFileFormat()
    discovered = ds.FileSystemDatasetFactory(storage, selector, fmt, options)
    explicit = ds.FileSystemDatasetFactory(storage, ["extra.csv"], fmt)
    from_info = ds.FileSystemDatasetFactory(storage, storage.get_file_info(selector), fmt)
    union = ds.UnionDatasetFactory([discovered, explicit, from_info])
    assert_type(discovered.root_partition, ds.Expression)
    explicit.root_partition = ds.field("year") == 2024
    assert_type(union.inspect_schemas(), list[pa.Schema])
    assert_type(union.inspect(promote_options="permissive", fragments=5), pa.Schema)
    base_factory: ds.DatasetFactory = discovered
    assert_type(base_factory.finish(), ds.Dataset)
    assert_type(union.finish(schema=union.inspect()), ds.Dataset)
    ds.FileSystemDatasetFactory(storage, "extra.csv", fmt)  # E: invalid-argument-type
    ds.UnionDatasetFactory([union.finish()])  # E: invalid-argument-type


def test_ipc_orc_formats():
    ipc_format = ds.IpcFileFormat()
    feather = ds.FeatherFileFormat()
    assert_type(ipc_format.equals(feather), bool)
    assert_type(ipc_format.default_extname, str)
    assert_type(feather.default_extname, str)
    options = ipc_format.make_write_options(compression="lz4")
    assert_type(options, ds.IpcFileWriteOptions)
    assert_type(options.format, ds.FileFormat)
    assert_type(options.write_options, ipc.IpcWriteOptions)
    options.write_options = ipc.IpcWriteOptions(compression="zstd")
    orc = ds.OrcFileFormat()
    assert_type(orc.equals(ds.OrcFileFormat()), bool)
    assert_type(orc.default_extname, str)
    orc.equals(feather)  # E: invalid-argument-type
    options.write_options = csv.WriteOptions()  # E: invalid-assignment


def test_csv_format():
    scan = ds.CsvFragmentScanOptions(
        convert_options=csv.ConvertOptions(check_utf8=True), read_options=csv.ReadOptions()
    )
    assert_type(scan.read_options, csv.ReadOptions)
    assert_type(scan.convert_options, csv.ConvertOptions)
    assert_type(scan.equals(ds.CsvFragmentScanOptions()), bool)
    fmt = ds.CsvFileFormat(
        parse_options=csv.ParseOptions(delimiter=";"), default_fragment_scan_options=scan
    )
    assert_type(fmt.parse_options, csv.ParseOptions)
    fmt.parse_options = csv.ParseOptions(delimiter="|")
    assert_type(fmt.equals(ds.CsvFileFormat()), bool)
    assert_type(fmt.default_fragment_scan_options, ds.FragmentScanOptions)
    fmt.default_fragment_scan_options = scan
    assert_type(scan.type_name, str)
    options = fmt.make_write_options(include_header=False)
    assert_type(options, core.CsvFileWriteOptions)
    assert_type(options.write_options, csv.WriteOptions)
    fmt.parse_options = csv.ReadOptions()  # E: invalid-assignment
    ds.CsvFragmentScanOptions(read_options=paj.ReadOptions())  # E: invalid-argument-type


def test_json_format():
    scan = ds.JsonFragmentScanOptions(parse_options=paj.ParseOptions(newlines_in_values=True))
    assert_type(scan.parse_options, paj.ParseOptions)
    assert_type(scan.read_options, paj.ReadOptions)
    assert_type(scan.equals(ds.JsonFragmentScanOptions()), bool)
    fmt = ds.JsonFileFormat(default_fragment_scan_options=scan)
    assert_type(fmt.equals(ds.JsonFileFormat(read_options=paj.ReadOptions())), bool)
    assert_type(fmt.default_extname, str)
    ds.JsonFileFormat(parse_options=csv.ParseOptions())  # E: invalid-argument-type
    scan.equals(ds.CsvFragmentScanOptions())  # E: invalid-argument-type


def test_parquet_scan_options():
    options = ds.ParquetFragmentScanOptions(
        use_buffered_stream=False,
        buffer_size=8192,
        pre_buffer=True,
        thrift_string_size_limit=4096,
        thrift_container_size_limit=1024,
        page_checksum_verification=True,
        schema_depth_limit=100,
        arrow_extensions_enabled=True,
    )
    assert_type(options.equals(ds.ParquetFragmentScanOptions()), bool)
    assert_type(options.use_buffered_stream, bool)
    assert_type(options.buffer_size, int)
    assert_type(options.pre_buffer, bool)
    assert_type(options.cache_options, pa.CacheOptions)
    assert_type(options.thrift_string_size_limit, int)
    assert_type(options.thrift_container_size_limit, int)
    assert_type(options.page_checksum_verification, bool)
    assert_type(options.schema_depth_limit, int)
    assert_type(options.arrow_extensions_enabled, bool)
    options.cache_options = pa.CacheOptions()
    ds.ParquetFragmentScanOptions(False)  # E: too-many-positional-arguments
    ds.ParquetFragmentScanOptions(buffer_size="8K")  # E: invalid-argument-type
    read = ds.ParquetReadOptions(
        dictionary_columns=["city"],
        coerce_int96_timestamp_unit="us",
        binary_type=pa.large_binary(),
        list_type=pa.LargeListType,
    )
    assert_type(read.dictionary_columns, set[str])
    assert_type(read.coerce_int96_timestamp_unit, str)
    assert_type(read.binary_type, pa.DataType)
    assert_type(read.list_type, type[pa.DataType])
    read.coerce_int96_timestamp_unit = None
    assert_type(read.equals(ds.ParquetReadOptions()), bool)
    fmt = ds.ParquetFileFormat(read_options=read, default_fragment_scan_options=options)
    assert_type(fmt.read_options, ds.ParquetReadOptions)
    assert_type(fmt.default_extname, str)
    assert_type(fmt.equals(ds.ParquetFileFormat()), bool)
    ds.ParquetFileFormat(read_options=options)  # E: invalid-argument-type


def test_parquet_fragments():
    fmt = ds.ParquetFileFormat()
    fragment = fmt.make_fragment("part.parquet", fs.LocalFileSystem(), row_groups=range(3))
    assert_type(fragment, ds.ParquetFileFragment)
    assert_type(fragment.ensure_complete_metadata(), None)
    assert_type(fragment.metadata, pq.FileMetaData)
    assert_type(fragment.num_row_groups, int)
    assert_type(fragment.row_groups, list[ds.RowGroupInfo])
    group = fragment.row_groups[0]
    assert_type(group.id, int)
    assert_type(group.metadata, pq.RowGroupMetaData)
    assert_type(group.schema, pa.Schema)
    assert_type(group.num_rows, int)
    assert_type(group.total_byte_size, int)
    assert_type(group.statistics, dict[str, parquet._NameStats])
    ds.RowGroupInfo(group.id, fragment.metadata.row_group(0), fragment.physical_schema)
    pred = ds.field("id") > 100
    assert_type(fragment.split_by_row_group(pred, group.schema), list[ds.ParquetFileFragment])
    assert_type(fragment.subset(filter=pred, schema=group.schema), ds.ParquetFileFragment)
    assert_type(fragment.subset(row_group_ids=[group.id]), ds.ParquetFileFragment)
    assert_type(fragment.subset(None, None, [0]), ds.ParquetFileFragment)
    fragment.subset()  # E: no-matching-overload
    fragment.subset(filter=pred, row_group_ids=[0])  # E: no-matching-overload
    ds.RowGroupInfo(0, fragment.metadata, group.schema)  # E: invalid-argument-type


def test_parquet_factory():
    storage = fs.LocalFileSystem()
    fmt = ds.ParquetFileFormat()
    factory = ds.HivePartitioning.discover()
    options = ds.ParquetFactoryOptions(
        partition_base_dir="data", partitioning=factory, validate_column_chunk_paths=True
    )
    assert_type(options.partition_base_dir, str)
    assert_type(options.partitioning, ds.Partitioning | None)
    assert_type(options.partitioning_factory, ds.PartitioningFactory | None)
    assert_type(options.validate_column_chunk_paths, bool)
    metadata = ds.ParquetDatasetFactory("data/_metadata", storage, fmt, options)
    data = ds.parquet_dataset(
        Path("data/_metadata"),
        schema=metadata.inspect(),
        filesystem=storage,
        format=fmt,
        partitioning=factory,
    )
    assert_type(data, ds.FileSystemDataset)
    ds.parquet_dataset("_metadata", format=ds.CsvFileFormat())  # E: invalid-argument-type
    ds.ParquetDatasetFactory("_metadata", storage, ds.IpcFileFormat())  # E: invalid-argument-type


def test_parquet_encryption():
    factory = pe.CryptoFactory(lambda config: pe.KmsClient())
    kms = pe.KmsConnectionConfig(kms_instance_id="warehouse")
    encrypt = pe.EncryptionConfiguration(footer_key="footer", column_keys={"key": ["id"]})
    decrypt = pe.DecryptionConfiguration()
    write_config = ds.ParquetEncryptionConfig(factory, kms, encryption_config=encrypt)
    read_config = ds.ParquetDecryptionConfig(factory, kms, decryption_config=decrypt)
    write = ds.ParquetFileFormat().make_write_options()
    assert_type(encryption.set_encryption_config(write, write_config), None)
    scan = ds.ParquetFragmentScanOptions(decryption_config=read_config)
    assert_type(scan.parquet_decryption_config, ds.ParquetDecryptionConfig | None)
    assert_type(scan.decryption_properties, pq.FileDecryptionProperties | None)
    assert_type(encryption.set_decryption_config(scan, read_config), None)
    properties = factory.file_decryption_properties(kms, decrypt)
    assert_type(encryption.set_decryption_properties(scan, properties), None)
    ds.ParquetDecryptionConfig(factory, kms, encrypt)  # E: invalid-argument-type
    ds.ParquetEncryptionConfig(factory, kms, decrypt)  # E: invalid-argument-type
    encryption.set_decryption_config(scan, write_config)  # E: invalid-argument-type


def test_parquet_write_options():
    fmt = ds.ParquetFileFormat()
    options = fmt.make_write_options(compression="snappy")
    assert_type(options, ds.ParquetFileWriteOptions)
    assert_type(options.update(use_dictionary=True), None)
    assert_type(options.format, ds.FileFormat)
    output: list[ds.WrittenFile] = []
    data = ds.dataset("input")
    assert_type(
        ds.write_dataset(
            data.scanner(),
            Path("output"),
            format=fmt,
            file_options=options,
            basename_template="part-{i}.parquet",
            partitioning=["year"],
            partitioning_flavor="hive",
            max_rows_per_file=1024,
            max_rows_per_group=256,
            file_visitor=output.append,
            existing_data_behavior="delete_matching",
            preserve_order=True,
        ),
        None,
    )
    written = output[0]
    assert_type(written.path, str)
    assert_type(written.metadata, pq.FileMetaData | None)
    assert_type(written.size, int)
    ds.WrittenFile(written.path, None, written.size)
    ds.write_dataset(data.to_batches(), "out", schema=data.schema, format="ipc")
    ds.write_dataset(data, "out", format="csv", partitioning=ds.partitioning(data.schema))
    ds.write_dataset(data, "out", existing_data_behavior="replace")  # E: invalid-argument-type
    ds.write_dataset(
        data,
        "out",
        partitioning=ds.partitioning(flavor="hive"),  # E: invalid-argument-type
    )
    paths: list[str] = []
    ds.write_dataset(data, "out", file_visitor=paths.append)  # E: invalid-argument-type
