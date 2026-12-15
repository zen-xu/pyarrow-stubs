import codecs

from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pyarrow as pa
import pyarrow.lib as lib

from typing_extensions import assert_type


if TYPE_CHECKING:
    from pyarrow._stubs_typing import Compression


def test_io_configuration():
    assert_type(pa.have_libhdfs(), bool)
    count = pa.io_thread_count()
    assert_type(count, int)
    assert_type(pa.set_io_thread_count(count + 1), None)
    pa.set_io_thread_count("auto")  # E: invalid-argument-type


def test_random_access_reader():
    with pa.BufferReader(b"0123456789") as reader:
        assert_type(reader, pa.BufferReader)
        assert_type(reader.mode, Literal["rb", "wb", "rb+", "ab"])
        assert_type(reader.readable(), bool)
        assert_type(reader.seekable(), bool)
        assert_type(reader.isatty(), bool)
        assert_type(reader.size(), int)
        assert_type(reader.metadata(), dict[str, bytes])
        assert_type(reader.seek(-2, whence=2), int)
        assert_type(reader.tell(), int)
        assert_type(reader.read_at(2, offset=4), bytes)
        assert_type(reader.read1(1), bytes)
        assert_type(reader.readinto(bytearray(1)), int)
        part = reader.get_stream(file_offset=2, nbytes=6)
        assert_type(part, pa.NativeFile)
        assert_type(part.read_buffer(2), pa.Buffer)
        assert_type(part.read(1), bytes)
        assert_type(part.readall(), bytes)
        assert_type(reader.download(BytesIO(), buffer_size=1024), None)
        assert_type(reader.download(Path("copy.bin")), None)
        reader.read_at(1)  # E: missing-argument
        reader.readinto("abc")  # E: invalid-argument-type
    assert_type(reader.closed, bool)
    pa.BufferReader("not a buffer")  # E: invalid-argument-type


def test_python_file_lines():
    with pa.PythonFile(BytesIO(b"a\nb\nc\n"), mode="rb") as source:
        assert_type(source, pa.PythonFile)
        assert_type(source.readline(size=2), bytes)
        assert_type(source.readlines(hint=1), list[bytes])
        assert_type(next(iter(source)), bytes)
    with pa.PythonFile(BytesIO(), mode="w") as dest:
        assert_type(dest.writable(), bool)
        assert_type(dest.writelines(line for line in (b"a\n", b"b\n")), None)
        assert_type(dest.write(memoryview(b"c\n")), int)
        assert_type(dest.truncate(4), None)
        assert_type(dest.truncate(), None)
        assert_type(dest.flush(), None)
        dest.write("text")  # E: invalid-argument-type
        dest.writelines(["text"])  # E: invalid-argument-type
    pa.PythonFile(BytesIO(), mode="a")  # E: invalid-argument-type


def test_os_file_and_memory_map():
    pool = pa.default_memory_pool()
    with pa.OSFile("data.bin", mode="ab", memory_pool=pool) as file:
        assert_type(file, pa.OSFile)
        assert_type(file.fileno(), int)
        assert_type(file.upload(BytesIO(b"data")), None)
    assert_type(pa.OSFile("data.bin").close(), None)
    with pa.MemoryMappedFile.create("index.bin", 1024) as mapping:
        assert_type(mapping, pa.MemoryMappedFile)
        assert_type(mapping.resize(2048), None)
    assert_type(pa.create_memory_map("out.bin", 64), pa.MemoryMappedFile)
    with pa.memory_map("index.bin", mode="r+") as mapped:
        assert_type(mapped, pa.MemoryMappedFile)
        assert_type(mapped.get_stream(0, 64), pa.NativeFile)
        assert_type(mapped.read_at(32, 16), bytes)
    pa.memory_map("data.bin", mode="a")  # E: invalid-argument-type
    pa.OSFile("data.bin", mode="r+")  # E: invalid-argument-type


def test_buffer_views_and_ownership():
    buf = pa.py_buffer(bytearray(b"abcdef"))
    assert_type(buf, pa.Buffer)
    assert_type(lib.as_buffer(memoryview(buf)), pa.Buffer)
    assert_type(lib.as_buffer(buf), pa.Buffer)
    assert_type(len(buf), int)
    assert_type(buf.size, int)
    assert_type(buf.address, int)
    assert_type(buf.is_mutable, bool)
    assert_type(buf.is_cpu, bool)
    assert_type(buf.device, pa.Device)
    assert_type(buf.memory_manager, pa.MemoryManager)
    assert_type(buf.device_type, pa.DeviceAllocationType)
    assert_type(buf.hex(), bytes)
    assert_type(buf.to_pybytes(), bytes)
    assert_type(buf[0], int)
    view = buf[1:4]
    assert_type(view, pa.Buffer)
    assert_type(view.parent, pa.Buffer | None)
    foreign = pa.foreign_buffer(buf.address + 1, view.size, base=buf)
    assert_type(foreign, pa.Buffer)
    assert_type(foreign.equals(view), bool)
    assert_type(buf.slice(offset=1, length=3), pa.Buffer)
    pa.py_buffer("text")  # E: invalid-argument-type
    pa.foreign_buffer(buf, 3)  # E: invalid-argument-type
    buf["1"]  # E: invalid-argument-type


def test_resizable_allocation():
    pool = pa.default_memory_pool()
    fixed = pa.allocate_buffer(16, pool, resizable=False)
    assert_type(fixed, pa.Buffer)
    fixed.resize(32)  # E: missing-attribute
    growable = pa.allocate_buffer(16, resizable=True)
    assert_type(growable, pa.ResizableBuffer)
    assert_type(pa.allocate_buffer(16, pool, True), pa.ResizableBuffer)
    assert_type(pa.allocate_buffer(16, resizable=fixed.is_mutable), pa.Buffer)
    assert_type(growable.resize(8, shrink_to_fit=True), None)
    assert_type(growable.equals(fixed), bool)
    assert_type(growable[:2], pa.Buffer)
    assert_type(growable.slice(2), pa.Buffer)
    pa.allocate_buffer(16, resizable="yes")  # E: no-matching-overload


def test_buffer_writers():
    counter = pa.MockOutputStream()
    assert_type(counter.write(b"payload"), int)
    assert_type(counter.size(), int)
    buf = pa.allocate_buffer(counter.size())
    with pa.FixedSizeBufferWriter(buf) as writer:
        assert_type(writer, pa.FixedSizeBufferWriter)
        assert_type(writer.set_memcopy_threads(2), None)
        assert_type(writer.set_memcopy_blocksize(1024), None)
        assert_type(writer.set_memcopy_threshold(4096), None)
        assert_type(writer.write(b"payload"), int)
    output = pa.BufferOutputStream(memory_pool=pa.default_memory_pool())
    assert_type(output.write(buf), int)
    assert_type(output.getvalue(), pa.Buffer)
    pa.FixedSizeBufferWriter(b"immutable")  # E: invalid-argument-type


def test_stream_factories():
    data = memoryview(bytearray(16))
    assert_type(pa.input_stream(data, compression=None), pa.NativeFile)
    assert_type(pa.output_stream(data), pa.NativeFile)
    assert_type(pa.input_stream(Path("input.gz")), pa.NativeFile)
    assert_type(pa.output_stream("out.gz", buffer_size=1024), pa.NativeFile)
    assert_type(pa.input_stream(BytesIO(), compression="gzip"), pa.NativeFile)
    assert_type(pa.output_stream(BytesIO(), compression=None), pa.NativeFile)
    assert_type(pa.input_stream(pa.BufferReader(data)), pa.NativeFile)
    assert_type(pa.output_stream(pa.BufferOutputStream()), pa.NativeFile)
    assert_type(pa.input_stream(pa.py_buffer(data)), pa.NativeFile)
    assert_type(pa.output_stream(pa.allocate_buffer(16)), pa.NativeFile)
    pa.input_stream(data, compression="zip")  # E: invalid-argument-type
    pa.output_stream(data, buffer_size="1K")  # E: invalid-argument-type


def test_buffered_and_compressed_streams():
    pool = pa.default_memory_pool()
    sink = pa.BufferOutputStream()
    output = pa.BufferedOutputStream(sink, 4096, memory_pool=pool)
    assert_type(output.detach(), pa.NativeFile)
    with pa.CompressedOutputStream(sink, "gzip") as compressor:
        assert_type(compressor, pa.CompressedOutputStream)
        assert_type(compressor.write(b"data"), int)
    source = pa.BufferReader(sink.getvalue())
    buffered = pa.BufferedInputStream(source, buffer_size=4096, memory_pool=pool)
    raw = buffered.detach()
    assert_type(raw, pa.NativeFile)
    with pa.CompressedInputStream(raw, "gzip") as decompressor:
        assert_type(decompressor, pa.CompressedInputStream)
        assert_type(decompressor.read(), bytes)
    pa.CompressedInputStream(source, "zip")  # E: invalid-argument-type
    pa.BufferedOutputStream(BytesIO(), 4096)  # E: invalid-argument-type


def test_transform_and_transcode():
    source = pa.BufferReader(b"abc")
    decoder = codecs.getincrementaldecoder("utf-8")()
    encoder = codecs.getincrementalencoder("utf-16")()
    transcode = lib.Transcoder(decoder, encoder)
    assert_type(transcode(pa.py_buffer(b"abc")), bytes)
    with pa.TransformInputStream(source, transcode) as converted:
        assert_type(converted, pa.TransformInputStream)
        assert_type(converted.read(), bytes)
    other = pa.BufferReader(b"abc")
    assert_type(pa.transcoding_input_stream(other, "ascii", "utf-8"), pa.NativeFile)
    pa.TransformInputStream(other, lambda buf: buf.size)  # E: invalid-argument-type


def test_cache_options():
    options = pa.CacheOptions(
        hole_size_limit=32, range_size_limit=4096, lazy=True, prefetch_limit=2
    )
    assert_type(options.hole_size_limit, int)
    assert_type(options.range_size_limit, int)
    assert_type(options.lazy, bool)
    assert_type(options.prefetch_limit, int)
    tuned = pa.CacheOptions.from_network_metrics(
        time_to_first_byte_millis=10,
        transfer_bandwidth_mib_per_sec=200,
        ideal_bandwidth_utilization_frac=0.8,
        max_ideal_request_size_mib=32,
    )
    assert_type(tuned, pa.CacheOptions)
    pa.CacheOptions(1024)  # E: too-many-positional-arguments
    options.prefetch_limit = "all"  # E: invalid-assignment


def test_codec_capabilities():
    codec = pa.Codec.detect(Path("archive.gz"))
    assert_type(codec, pa.Codec)
    assert_type(codec.name, Compression)
    assert_type(codec.compression_level, int | None)
    assert_type(pa.Codec.is_available(codec.name), bool)
    assert_type(pa.Codec.supports_compression_level("zstd"), bool)
    assert_type(pa.Codec.default_compression_level("zstd"), int)
    assert_type(pa.Codec.minimum_compression_level("zstd"), int)
    assert_type(pa.Codec.maximum_compression_level("zstd"), int)
    pa.Codec("zip")  # E: invalid-argument-type
    pa.Codec("zstd", compression_level="fast")  # E: invalid-argument-type


def test_codec_round_trip():
    codec = pa.Codec("zstd", compression_level=3)
    pool = pa.default_memory_pool()
    data = memoryview(b"example")
    compressed = codec.compress(data, memory_pool=pool)
    assert_type(compressed, pa.Buffer)
    assert_type(codec.compress(data, asbytes=False), pa.Buffer)
    assert_type(codec.compress(data, True, pool), bytes)
    assert_type(codec.decompress(compressed, len(data)), pa.Buffer)
    assert_type(codec.decompress(compressed, len(data), asbytes=False), pa.Buffer)
    assert_type(codec.decompress(compressed, len(data), True, pool), bytes)
    assert_type(codec.decompress(compressed, decompressed_size=len(data), asbytes=True), bytes)
    flag = pa.Codec.is_available("zstd")
    assert_type(codec.compress(data, asbytes=flag), pa.Buffer | bytes)
    assert_type(codec.decompress(compressed, len(data), asbytes=flag), pa.Buffer | bytes)
    codec.compress("text")  # E: invalid-argument-type
    codec.decompress(compressed)  # E: no-matching-overload
    codec.decompress(compressed, len(data), asbytes=1)  # E: no-matching-overload


def test_compression_helpers():
    pool = pa.default_memory_pool()
    data = b"example"
    compressed = pa.compress(data)
    assert_type(compressed, pa.Buffer)
    assert_type(pa.compress(data, codec="lz4", asbytes=False), pa.Buffer)
    assert_type(pa.compress(data, asbytes=True), bytes)
    assert_type(pa.compress(data, "lz4", True, pool), bytes)
    assert_type(pa.decompress(compressed, len(data)), pa.Buffer)
    assert_type(pa.decompress(compressed, len(data), asbytes=False), pa.Buffer)
    assert_type(pa.decompress(compressed, len(data), asbytes=True), bytes)
    assert_type(pa.decompress(compressed, len(data), "lz4", True, pool), bytes)
    flag = compressed.is_mutable
    assert_type(pa.compress(data, asbytes=flag), pa.Buffer | bytes)
    assert_type(pa.decompress(compressed, len(data), asbytes=flag), pa.Buffer | bytes)
    pa.compress(data, codec="zip")  # E: no-matching-overload
    pa.decompress(compressed, decompressed_size="7")  # E: no-matching-overload
    pa.decompress(compressed)  # E: no-matching-overload
