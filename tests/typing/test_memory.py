import pyarrow as pa

from typing_extensions import assert_type


def test_pool_statistics():
    pool = pa.default_memory_pool()
    assert_type(pool, pa.MemoryPool)
    assert_type(pool.backend_name, str)
    assert_type(pool.bytes_allocated(), int)
    assert_type(pool.total_bytes_allocated(), int)
    assert_type(pool.num_allocations(), int)
    assert_type(pool.max_memory(), int | None)
    assert_type(pool.print_stats(), None)
    assert_type(pool.release_unused(), None)
    assert_type(pa.total_allocated_bytes(), int)
    pool.backend_name = "system"  # E: invalid-assignment


def test_tracking_allocations():
    parent = pa.system_memory_pool()
    assert_type(parent, pa.MemoryPool)
    tracked = pa.proxy_memory_pool(parent)
    assert_type(tracked, pa.ProxyMemoryPool)
    logged = pa.logging_memory_pool(tracked)
    assert_type(logged, pa.LoggingMemoryPool)
    assert_type(pa.allocate_buffer(128, memory_pool=logged), pa.Buffer)
    assert_type(tracked.bytes_allocated(), int)
    assert_type(pa.set_memory_pool(logged), None)
    assert_type(pa.log_memory_allocations(), None)
    assert_type(pa.log_memory_allocations(enable=False), None)
    pa.proxy_memory_pool(None)  # E: invalid-argument-type
    pa.logging_memory_pool("system")  # E: invalid-argument-type
    pa.set_memory_pool(parent.backend_name)  # E: invalid-argument-type


def test_allocator_backends():
    backends = pa.supported_memory_backends()
    assert_type(backends, list[str])
    if "jemalloc" in backends:
        assert_type(pa.jemalloc_set_decay_ms(100), None)
        assert_type(pa.jemalloc_memory_pool(), pa.MemoryPool)
    if "mimalloc" in backends:
        assert_type(pa.mimalloc_memory_pool(), pa.MemoryPool)
    pa.jemalloc_set_decay_ms("100ms")  # E: invalid-argument-type
