from typing import TYPE_CHECKING

import pyarrow as pa

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow.cuda as cuda
    import pyarrow.ipc as ipc


def test_context():
    assert_type(cuda.Context.get_num_devices(), int)
    context = cuda.Context(device_number=0)
    assert_type(context.device_number, int)
    assert_type(context.handle, int)
    shared = cuda.Context(context.device_number, handle=context.handle)
    assert_type(shared.device, pa.Device)
    assert_type(shared.memory_manager, pa.MemoryManager)
    assert_type(shared.bytes_allocated, int)
    assert_type(cuda.Context.from_numba(context.to_numba()), cuda.Context)
    assert_type(cuda.Context.from_numba(), cuda.Context)
    assert_type(shared.synchronize(), None)
    cuda.Context(handle="gpu")  # E: invalid-argument-type


def test_memory_views_and_copies():
    context = cuda.Context()
    host = cuda.new_host_buffer(64, device=context.device_number)
    assert_type(host, cuda.HostBuffer)
    assert_type(host.size, int)
    address = context.get_device_address(host.address)
    assert_type(address, int)
    view = context.foreign_buffer(address, host.size, base=host)
    assert_type(view, cuda.CudaBuffer)
    assert_type(context.buffer_from_object(host), cuda.CudaBuffer)
    buf = context.new_buffer(host.size)
    assert_type(buf, cuda.CudaBuffer)
    assert_type(buf.context, cuda.Context)
    assert_type(cuda.CudaBuffer.from_buffer(buf), cuda.CudaBuffer)
    assert_type(cuda.CudaBuffer.from_numba(buf.to_numba()), cuda.CudaBuffer)
    src = context.buffer_from_data(host, offset=4, size=8)
    assert_type(src, cuda.CudaBuffer)
    assert_type(context.buffer_from_data(b"abc"), cuda.CudaBuffer)
    assert_type(buf.copy_from_device(src, position=8, nbytes=4), int)
    assert_type(buf.copy_from_host(memoryview(b"data"), position=4), int)
    assert_type(buf.copy_to_host(position=4, nbytes=8, buf=host), pa.Buffer)
    assert_type(buf.copy_to_host(memory_pool=pa.default_memory_pool(), resizable=True), pa.Buffer)
    assert_type(buf.slice(4, length=4), cuda.CudaBuffer)
    assert_type(buf.to_pybytes(), bytes)
    buf.copy_from_device(host)  # E: invalid-argument-type
    buf.copy_from_host("data")  # E: invalid-argument-type
    context.buffer_from_data([1, 2])  # E: invalid-argument-type


def test_ipc_handle_and_files():
    ctx = cuda.Context()
    device = ctx.new_buffer(1024)
    handle = device.export_for_ipc()
    assert_type(handle, cuda.IpcMemHandle)
    wire = handle.serialize(pool=pa.default_memory_pool())
    assert_type(wire, pa.Buffer)
    restored = cuda.IpcMemHandle.from_buffer(wire)
    assert_type(restored, cuda.IpcMemHandle)
    assert_type(ctx.open_ipc_buffer(restored), cuda.CudaBuffer)
    ctx.open_ipc_buffer(wire)  # E: invalid-argument-type
    writer = cuda.BufferWriter(device)
    writer.buffer_size = 256
    assert_type(writer.buffer_size, int)
    assert_type(writer.writeat(4, b"data"), None)
    assert_type(writer.num_bytes_buffered, int)
    assert_type(cuda.BufferReader(device).read_buffer(nbytes=8), cuda.CudaBuffer)
    writer.buffer_size = "256"  # E: invalid-assignment
    cuda.BufferWriter(wire)  # E: invalid-argument-type


def test_ipc_batches():
    ctx = cuda.Context()
    pool = pa.default_memory_pool()
    batch = pa.record_batch({"value": [1, 2]})
    buf = cuda.serialize_record_batch(batch, ctx)
    assert_type(buf, cuda.CudaBuffer)
    assert_type(cuda.read_message(buf, pool=pool), ipc.Message)
    assert_type(cuda.read_message(cuda.BufferReader(buf)), ipc.Message)
    result = cuda.read_record_batch(buf, schema=batch.schema, dictionary_memo=None, pool=pool)
    assert_type(result, pa.RecordBatch)
    cuda.read_message(buf, pool=ctx.memory_manager)  # E: invalid-argument-type
    cuda.read_record_batch(buf, batch.schema, pool)  # E: too-many-positional-arguments
    cuda.read_record_batch(pa.py_buffer(b"host"), batch.schema)  # E: invalid-argument-type
