import pyarrow as pa
import pyarrow.lib as lib

from typing_extensions import assert_type


def test_device_and_memory_manager():
    manager = pa.default_cpu_memory_manager()
    assert_type(manager, pa.MemoryManager)
    assert_type(manager.is_cpu, bool)
    device = manager.device
    assert_type(device, pa.Device)
    assert_type(device.type_name, str)
    assert_type(device.device_id, int)
    assert_type(device.is_cpu, bool)
    assert_type(device.device_type, pa.DeviceAllocationType)
    assert_type(device.device_type | pa.DeviceAllocationType.CUDA, pa.DeviceAllocationType)


def test_string_builders():
    pool = pa.default_memory_pool()
    sb = lib.StringBuilder(pool)
    assert_type(sb.append("hello"), None)
    assert_type(sb.append(b"world"), None)
    assert_type(sb.append(None), None)
    assert_type(sb.append_values(["a", b"b", None]), None)
    assert_type(sb.null_count, int)
    assert_type(len(sb), int)
    assert_type(sb.finish(), pa.StringArray)
    sb.append(123)  # E: invalid-argument-type
    sb.append_values([1, 2])  # E: invalid-argument-type

    svb = lib.StringViewBuilder(pool)
    assert_type(svb.append("hello"), None)
    assert_type(svb.append_values(["x", None]), None)
    assert_type(svb.null_count, int)
    assert_type(len(svb), int)
    assert_type(svb.finish(), pa.StringViewArray)
    svb.append(123)  # E: invalid-argument-type
