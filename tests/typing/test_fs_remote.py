from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.fs as fs

from typing_extensions import assert_type


def test_s3_runtime():
    assert_type(fs.initialize_s3(fs.S3LogLevel.Warn, num_event_loop_threads=2), None)
    assert_type(fs.ensure_s3_initialized(), None)
    assert_type(fs.resolve_s3_region("bucket"), str)
    assert_type(fs.finalize_s3(), None)
    assert_type(fs.ensure_s3_finalized(), None)
    fs.initialize_s3(fs.S3LogLevel.Info)
    fs.initialize_s3(log_level="Debug")  # E: invalid-argument-type
    fs.resolve_s3_region(None)  # E: invalid-argument-type


def test_s3_filesystem():
    retry = fs.AwsStandardS3RetryStrategy(max_attempts=5)
    assert_type(retry.max_attempts, int)
    assert_type(fs.S3RetryStrategy().max_attempts, int)
    storage = fs.S3FileSystem(
        anonymous=True,
        region="us-east-1",
        request_timeout=5.5,
        connect_timeout=1.5,
        endpoint_override="localhost:9000",
        scheme="http",
        proxy_options={"scheme": "http", "host": "localhost", "port": 1080},
        retry_strategy=retry,
        default_metadata=pa.KeyValueMetadata({"Content-Type": "text/csv"}),
        background_writes=False,
        allow_delayed_open=True,
        allow_bucket_creation=True,
        allow_bucket_deletion=False,
        check_directory_existence_before_creation=True,
        force_virtual_addressing=True,
        tls_ca_file_path="/etc/ssl/certs.pem",
    )
    assert_type(storage.region, str)
    assert_type(storage.get_file_info("bucket/file"), fs.FileInfo)
    fs.S3FileSystem(
        role_arn="arn:aws:iam::123456789012:role/reader",
        session_name="test",
        load_frequency=1200,
        proxy_options="http://localhost:1080",
        retry_strategy=fs.AwsDefaultS3RetryStrategy(2),
    )
    fs.AwsStandardS3RetryStrategy("5")  # E: invalid-argument-type
    fs.S3FileSystem(scheme="ftp")  # E: invalid-argument-type
    fs.S3FileSystem(
        proxy_options=(  # E: invalid-argument-type
            {"scheme": "http", "host": "proxy"}  # E: missing-typed-dict-key
        )
    )
    fs.S3FileSystem(retry_strategy=3)  # E: invalid-argument-type


def test_azure_filesystem():
    azure = fs.AzureFileSystem(
        "account",
        client_id="client-id",
        client_secret="client-secret",
        tenant_id="tenant-id",
        blob_storage_authority="localhost:10000",
        dfs_storage_authority="localhost:10001",
        blob_storage_scheme="http",
        dfs_storage_scheme="https",
    )
    assert_type(azure.open_input_file("container/file"), pa.NativeFile)
    fs.AzureFileSystem("account", "key")  # E: too-many-positional-arguments
    fs.AzureFileSystem("account", dfs_storage_scheme="ftp")  # E: invalid-argument-type
    fs.AzureFileSystem("account", blob_storage_schema="http")  # E: unknown-argument


def test_google_cloud_storage():
    gcs = fs.GcsFileSystem(
        anonymous=True,
        project_id="project",
        default_bucket_location="EU",
        default_metadata={"source": "client"},
        retry_time_limit=timedelta(seconds=5),
        scheme="http",
        endpoint_override="localhost:9000",
    )
    assert_type(gcs.default_bucket_location, str)
    assert_type(gcs.project_id, str | None)
    fs.GcsFileSystem(access_token="token", credential_token_expiration=datetime.now(timezone.utc))
    fs.GcsFileSystem(retry_time_limit=60)  # E: invalid-argument-type
    fs.GcsFileSystem(credential_token_expiration=60)  # E: invalid-argument-type


def test_hadoop_filesystem():
    hdfs = fs.HadoopFileSystem(
        "default",
        0,
        user="reader",
        replication=2,
        buffer_size=4096,
        default_block_size=134217728,
        kerb_ticket=Path("ticket.cache"),
        extra_conf={"dfs.client.read.shortcircuit": "true"},
    )
    assert_type(hdfs.get_file_info("/warehouse"), fs.FileInfo)
    assert_type(fs.HadoopFileSystem.from_uri("hdfs://host:8020/?user=test"), fs.HadoopFileSystem)
    fs.HadoopFileSystem("host", "8020")  # E: invalid-argument-type
    fs.HadoopFileSystem("host", 8020, "reader")  # E: too-many-positional-arguments
    fs.HadoopFileSystem.from_uri(8020)  # E: invalid-argument-type
