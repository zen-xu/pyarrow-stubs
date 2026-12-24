import datetime as dt

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import pyarrow.parquet as pq
import pyarrow.parquet.encryption as pe

from pyarrow import _parquet, _parquet_encryption
from typing_extensions import assert_type


def test_read_and_write_table():
    table = pa.table({"id": [1, 2], "name": ["a", "b"]})
    sorting = pq.SortingColumn.from_ordering(
        table.schema, [("id", "ascending"), "name"], null_placement="at_start"
    )
    assert_type(sorting, tuple[pq.SortingColumn, ...])
    ordering = pq.SortingColumn.to_ordering(table.schema, sorting)
    assert_type(
        ordering,
        tuple[
            tuple[tuple[str, Literal["ascending", "descending"]], ...],
            Literal["at_start", "at_end"],
        ],
    )
    pq.write_table(
        table,
        Path("data.parquet"),
        row_group_size=1024,
        version="2.6",
        use_dictionary=["name"],
        compression={"id": "zstd", "name": "snappy"},
        write_statistics=["id"],
        coerce_timestamps="us",
        compression_level={"id": 3},
        use_byte_stream_split=["id"],
        column_encoding={"id": "PLAIN"},
        data_page_version="2.0",
        sorting_columns=sorting,
        store_decimal_as_integer=True,
        write_time_adjusted_to_utc=True,
        max_rows_per_page=10000,
        bloom_filter_options={"id": {"ndv": 1000, "fpp": 0.01}},
        use_content_defined_chunking=True,
    )
    assert_type(
        pq.read_table(
            "data.parquet",
            columns=["id"],
            filters=[("id", ">=", 1)],
            filesystem=fs.LocalFileSystem(),
            memory_map=True,
            page_checksum_verification=True,
            binary_type=pa.large_binary(),
            list_type=pa.LargeListType,
            schema_depth_limit=100,
            arrow_extensions_enabled=True,
        ),
        pa.Table,
    )
    assert_type(
        pq.read_table([Path("a.parquet"), Path("b.parquet")], columns={"x": pc.field("id")}),
        pa.Table,
    )
    assert_type(pq.read_pandas(BytesIO(), columns=["id"], use_threads=False), pa.Table)
    assert_type(pq.filters_to_expression([[("id", "==", 1)]]), pc.Expression)
    assert_type(pq.filters_to_expression(pc.field("id") > 1), pc.Expression)
    pq.write_table(table, "data.parquet", compression="bz2")  # E: invalid-argument-type
    pq.write_table(table, "data.parquet", version="3.0")  # E: invalid-argument-type
    pq.write_table(table, "data.parquet", use_dictionary="name")  # E: invalid-argument-type
    pq.write_table(table, "data.parquet", coerce_timestamps="ns")  # E: invalid-argument-type
    pq.write_table(table, "data.parquet", data_page_version="3.0")  # E: invalid-argument-type
    pq.read_table("data.parquet", ["id"])  # E: too-many-positional-arguments


def test_parquet_file_and_writer():
    schema = pa.schema([("id", pa.int64()), ("name", pa.string())])
    table = pa.table({"id": [1, 2], "name": ["a", "b"]})
    batch = table.to_batches()[0]
    with pq.ParquetWriter(
        "out.parquet",
        schema,
        use_dictionary=True,
        compression="zstd",
        write_page_index=True,
        write_page_checksum=True,
        write_time_adjusted_to_utc=True,
        max_rows_per_page=10000,
        bloom_filter_options={"id": {"ndv": 100}},
        use_content_defined_chunking={"min_chunk_size": 1024, "max_chunk_size": 4096},
    ) as writer:
        assert_type(writer, pq.ParquetWriter)
        assert_type(writer.is_open, bool)
        assert_type(writer.writer, _parquet.ParquetWriter)
        assert_type(writer.write(table, row_group_size=10), None)
        assert_type(writer.write(batch), None)
        assert_type(writer.write_batch(batch), None)
        assert_type(writer.write_table(table), None)
        assert_type(writer.add_key_value_metadata({"author": "test"}), None)
        assert_type(writer.add_key_value_metadata({b"v": b"1"}), None)
        writer.write_batch(table)  # E: invalid-argument-type
        writer.write_table(batch)  # E: invalid-argument-type
    with pq.ParquetFile(
        "out.parquet",
        memory_map=True,
        pre_buffer=True,
        filesystem=fs.LocalFileSystem(),
        binary_type=pa.large_binary(),
        list_type=pa.LargeListType,
        schema_depth_limit=100,
        arrow_extensions_enabled=True,
    ) as reader:
        assert_type(reader, pq.ParquetFile)
        assert_type(reader.metadata, pq.FileMetaData)
        assert_type(reader.schema, pq.ParquetSchema)
        assert_type(reader.schema_arrow, pa.Schema)
        assert_type(reader.num_row_groups, int)
        assert_type(reader.closed, bool)
        assert_type(reader.read(columns=["id"], use_threads=False), pa.Table)
        assert_type(reader.read_row_group(0, columns=["id"]), pa.Table)
        assert_type(reader.read_row_groups([0], use_pandas_metadata=True), pa.Table)
        assert_type(reader.iter_batches(batch_size=16, row_groups=[0]), Iterator[pa.RecordBatch])
        assert_type(reader.scan_contents(columns=["id"], batch_size=128), int)
        reader.read_row_group("0")  # E: invalid-argument-type
        reader.read_row_groups(0)  # E: invalid-argument-type


def test_parquet_dataset_and_metadata_io():
    table = pa.table({"year": [2024, 2025], "value": [1, 2]})
    written: list[str] = []

    def visitor(item: ds.WrittenFile) -> None:
        written.append(item.path)

    pq.write_to_dataset(
        table,
        Path("dataset"),
        partition_cols=["year"],
        filesystem=fs.LocalFileSystem(),
        schema=table.schema,
        basename_template="part-{i}.parquet",
        use_threads=True,
        file_visitor=visitor,
        existing_data_behavior="overwrite_or_ignore",
    )
    pq.write_to_dataset(
        table,
        "dataset",
        existing_data_behavior="append",  # E: invalid-argument-type
    )

    meta = pq.read_metadata("data.parquet", memory_map=True, arrow_extensions_enabled=True)
    assert_type(meta, pq.FileMetaData)
    assert_type(pq.read_schema(Path("data.parquet"), arrow_extensions_enabled=True), pa.Schema)
    assert_type(
        pq.write_metadata(table.schema, "dataset/_metadata", metadata_collector=[meta]), None
    )

    dataset = pq.ParquetDataset(
        "dataset",
        filesystem=fs.LocalFileSystem(),
        filters=[("year", ">=", 2024)],
        partitioning="hive",
        ignore_prefixes=[".", "_"],
        binary_type=pa.large_binary(),
        list_type=pa.LargeListType,
        schema_depth_limit=100,
        arrow_extensions_enabled=True,
    )
    assert_type(dataset.schema, pa.Schema)
    assert_type(dataset.read(columns=["value"]), pa.Table)
    assert_type(dataset.read_pandas(columns=["value"]), pa.Table)
    assert_type(dataset.fragments, list[ds.ParquetFileFragment])
    assert_type(dataset.files, list[str])
    assert_type(dataset.filesystem, fs.FileSystem)
    assert_type(dataset.partitioning, ds.Partitioning)
    assert_type(dataset.equals(dataset), bool)
    dataset.equals(table)  # E: invalid-argument-type


def test_parquet_metadata_and_low_level_reader():
    reader = pq.ParquetReader(pa.default_memory_pool())
    reader.open(
        Path("data.parquet"),
        use_memory_map=True,
        pre_buffer=True,
        binary_type=pa.large_binary(),
        list_type=pa.LargeListType,
        schema_depth_limit=100,
        arrow_extensions_enabled=True,
    )
    assert_type(reader.column_paths, list[list[str]])
    assert_type(reader.schema_arrow, pa.Schema)
    assert_type(reader.num_row_groups, int)
    assert_type(reader.column_name_idx("id"), int)
    assert_type(reader.read_column(0), pa.ChunkedArray[Any])
    assert_type(reader.read_row_group(0, [0]), pa.Table)
    assert_type(reader.read_row_groups([0], [0]), pa.Table)
    assert_type(reader.read_all([0]), pa.Table)
    assert_type(reader.iter_batches(10, [0]), Iterator[pa.RecordBatch])
    assert_type(reader.scan_contents([0]), int)
    assert_type(reader.closed, bool)
    reader.set_use_threads(True)
    reader.set_batch_size(64)

    meta = reader.metadata
    assert_type(meta.num_columns, int)
    assert_type(meta.num_rows, int)
    assert_type(meta.num_row_groups, int)
    assert_type(meta.serialized_size, int)
    assert_type(meta.format_version, str)
    assert_type(meta.created_by, str)
    assert_type(meta.metadata, dict[bytes, bytes] | None)
    assert_type(meta.to_dict(), _parquet._FileMetaData)
    meta.set_file_path("part-0.parquet")
    meta.append_row_groups(meta)
    meta.write_metadata_file(BytesIO())

    pq_schema = meta.schema
    assert_type(pq_schema, pq.ParquetSchema)
    assert_type(len(pq_schema), int)
    assert_type(pq_schema.names, list[str])
    assert_type(pq_schema.to_arrow_schema(), pa.Schema)
    col_schema = pq_schema[0]
    assert_type(col_schema, pq.ColumnSchema)
    assert_type(col_schema.name, str)
    assert_type(col_schema.path, str)
    assert_type(col_schema.max_definition_level, int)
    assert_type(col_schema.max_repetition_level, int)
    assert_type(col_schema.logical_type, pq.ParquetLogicalType)
    assert_type(col_schema.logical_type.to_json(), str)
    assert_type(col_schema.length, int | None)
    assert_type(col_schema.precision, int | None)
    assert_type(col_schema.scale, int | None)

    rg = meta.row_group(0)
    assert_type(rg, pq.RowGroupMetaData)
    assert_type(rg.num_columns, int)
    assert_type(rg.num_rows, int)
    assert_type(rg.total_byte_size, int)
    assert_type(rg.sorting_columns, tuple[pq.SortingColumn, ...])
    assert_type(rg.to_dict(), _parquet._RowGroupMetaData)

    chunk = rg.column(0)
    assert_type(chunk, pq.ColumnChunkMetaData)
    assert_type(chunk.file_offset, int)
    assert_type(chunk.file_path, str | None)
    assert_type(chunk.num_values, int)
    assert_type(chunk.path_in_schema, str)
    assert_type(chunk.is_stats_set, bool)
    assert_type(chunk.is_geo_stats_set, bool)
    assert_type(chunk.bloom_filter_offset, int | None)
    assert_type(chunk.bloom_filter_length, int | None)
    geo_stats = chunk.geo_statistics
    assert_type(geo_stats, _parquet.GeoStatistics | None)
    if geo_stats is not None:
        assert_type(geo_stats.geospatial_types, list[int] | None)
        assert_type(geo_stats.xmin, float | None)
        assert_type(geo_stats.xmax, float | None)
        assert_type(geo_stats.ymin, float | None)
        assert_type(geo_stats.ymax, float | None)
        assert_type(geo_stats.zmin, float | None)
        assert_type(geo_stats.zmax, float | None)
        assert_type(geo_stats.mmin, float | None)
        assert_type(geo_stats.mmax, float | None)
        assert_type(geo_stats.to_dict(), _parquet._GeoStatistics)
    assert_type(chunk.has_dictionary_page, bool)
    assert_type(chunk.dictionary_page_offset, int | None)
    assert_type(chunk.data_page_offset, int)
    assert_type(chunk.total_compressed_size, int)
    assert_type(chunk.total_uncompressed_size, int)
    assert_type(chunk.has_offset_index, bool)
    assert_type(chunk.has_column_index, bool)
    assert_type(chunk.metadata, dict[bytes, bytes] | None)
    assert_type(chunk.to_dict(), _parquet._ColumnChunkMetaData)

    stats = chunk.statistics
    assert_type(stats, pq.Statistics | None)
    if stats is not None:
        assert_type(stats.has_min_max, bool)
        assert_type(stats.has_null_count, bool)
        assert_type(stats.has_distinct_count, bool)
        assert_type(stats.min_raw, bool | int | float | bytes | None)
        assert_type(stats.max_raw, bool | int | float | bytes | None)
        assert_type(stats.null_count, int | None)
        assert_type(stats.distinct_count, int | None)
        assert_type(stats.num_values, int)
        assert_type(stats.logical_type, pq.ParquetLogicalType)
        assert_type(stats.to_dict(), _parquet._Statistics)
    reader.close()


def test_parquet_encryption():
    class InMemoryKmsClient(pe.KmsClient):
        def wrap_key(self, key_bytes: bytes, master_key_identifier: str) -> str:
            return master_key_identifier

        def unwrap_key(self, wrapped_key: str, master_key_identifier: str) -> bytes:
            return b"0123456789abcdef"

    kms_conf = pe.KmsConnectionConfig(
        kms_instance_id="local",
        kms_instance_url="https://kms.example",
        key_access_token="token",
        custom_kms_conf={"env": "test"},
    )
    assert_type(kms_conf.kms_instance_id, str)
    assert_type(kms_conf.custom_kms_conf, dict[str, str])
    kms_conf.refresh_key_access_token("new-token")

    enc_conf = pe.EncryptionConfiguration(
        "footer_key",
        column_keys={"col_key": ["id"]},
        encryption_algorithm="AES_GCM_V1",
        plaintext_footer=False,
        double_wrapping=True,
        cache_lifetime=dt.timedelta(minutes=5),
        internal_key_material=True,
        data_key_length_bits=128,
        uniform_encryption=True,
    )
    assert_type(enc_conf.footer_key, str)
    assert_type(enc_conf.column_keys, dict[str, list[str]])
    assert_type(enc_conf.cache_lifetime, dt.timedelta)
    assert_type(enc_conf.uniform_encryption, bool)

    dec_conf = pe.DecryptionConfiguration(
        cache_lifetime=dt.timedelta(minutes=10), read_kms_url=True
    )
    assert_type(dec_conf.cache_lifetime, dt.timedelta)
    assert_type(dec_conf.read_kms_url, bool)

    factory = pe.CryptoFactory(lambda cfg: InMemoryKmsClient())
    local_fs = fs.LocalFileSystem()
    enc_props = factory.file_encryption_properties(
        kms_conf, enc_conf, parquet_file_path="enc.parquet", filesystem=local_fs
    )
    dec_props = factory.file_decryption_properties(
        kms_conf, dec_conf, parquet_file_path="enc.parquet", filesystem=local_fs
    )
    assert_type(enc_props, pq.FileEncryptionProperties)
    assert_type(dec_props, pq.FileDecryptionProperties)
    assert_type(factory.rotate_master_keys(kms_conf, "enc.parquet", local_fs), None)
    factory.remove_cache_entries_for_token("token")
    factory.remove_cache_entries_for_all_tokens()

    km = _parquet_encryption.KeyMaterial.parse(b"{}")
    assert_type(km, _parquet_encryption.KeyMaterial)
    assert_type(km.is_footer_key, bool)
    assert_type(km.is_double_wrapped, bool)
    assert_type(km.master_key_id, str)
    assert_type(km.wrapped_dek, str)
    assert_type(km.kek_id, str)
    assert_type(km.wrapped_kek, str)
    assert_type(km.kms_instance_id, str)
    assert_type(km.kms_instance_url, str)
    store = _parquet_encryption.FileSystemKeyMaterialStore.for_file("enc.parquet", local_fs)
    assert_type(store, _parquet_encryption.FileSystemKeyMaterialStore)
    assert_type(store.get_key_id_set(), list[bytes])
    assert_type(store.get_key_material("footer"), _parquet_encryption.KeyMaterial)
    assert_type(
        pe.create_encryption_properties(
            footer_key=b"0123456789abcdef",
            aad_prefix=b"prefix",
            encryption_algorithm="AES_GCM_V1",
            plaintext_footer=False,
        ),
        pq.FileEncryptionProperties,
    )
    assert_type(
        pe.create_decryption_properties(
            footer_key=b"0123456789abcdef",
            aad_prefix=b"prefix",
            check_footer_integrity=True,
            allow_plaintext_files=False,
        ),
        pq.FileDecryptionProperties,
    )

    table = pa.table({"id": [1, 2]})
    pq.write_table(table, "enc.parquet", encryption_properties=enc_props)
    assert_type(pq.read_table("enc.parquet", decryption_properties=dec_props), pa.Table)
    assert_type(pq.read_metadata("enc.parquet", decryption_properties=dec_props), pq.FileMetaData)
    assert_type(pq.read_schema("enc.parquet", decryption_properties=dec_props), pa.Schema)

    pe.EncryptionConfiguration(123)  # E: invalid-argument-type
    pe.KmsConnectionConfig("local")  # E: too-many-positional-arguments
    factory.file_encryption_properties(kms_conf, dec_conf)  # E: invalid-argument-type
    pq.write_table(
        table,
        "enc.parquet",
        encryption_properties=dec_props,  # E: invalid-argument-type
    )
    pq.read_table("enc.parquet", decryption_properties=enc_props)  # E: invalid-argument-type
