from typing import Literal

import pyarrow as pa
import pyarrow.lib as lib

from typing_extensions import assert_type


def test_list_types_preserve_child():
    child = pa.field("item", pa.string(), nullable=False)
    values = pa.list_(child)
    assert_type(values, pa.ListType[lib.StringType])
    assert_type(values.value_type, lib.StringType)
    assert_type(values.value_field, pa.Field[lib.StringType])
    assert_type(pa.list_(pa.string(), -1), pa.ListType[lib.StringType])
    fixed = pa.list_(child, 4)
    assert_type(fixed, pa.FixedSizeListType[lib.StringType, int])
    assert_type(fixed.value_field, pa.Field[lib.StringType])
    assert_type(fixed.value_type, lib.StringType)
    assert_type(fixed.list_size, int)
    pa.list_(child, "4")  # E: no-matching-overload


def test_list_variants():
    large = pa.large_list(pa.int64())
    assert_type(large, pa.LargeListType[lib.Int64Type])
    assert_type(large.value_type, lib.Int64Type)
    assert_type(large.value_field, pa.Field[lib.Int64Type])
    view = pa.list_view(large.value_field)
    assert_type(view, pa.ListViewType[lib.Int64Type])
    assert_type(view.value_type, lib.Int64Type)
    assert_type(view.value_field, pa.Field[lib.Int64Type])
    nested = pa.large_list_view(view)
    assert_type(nested, pa.LargeListViewType[pa.ListViewType[lib.Int64Type]])
    assert_type(nested.value_type.value_type, lib.Int64Type)
    assert_type(nested.value_field.type, pa.ListViewType[lib.Int64Type])


def test_map_keys_and_values():
    attrs = pa.map_(pa.string(), pa.int32())
    assert_type(attrs, pa.MapType[lib.StringType, lib.Int32Type, Literal[False]])
    assert_type(attrs.key_field, pa.Field[lib.StringType])
    assert_type(attrs.item_field, pa.Field[lib.Int32Type])
    assert_type(attrs.key_type, lib.StringType)
    assert_type(attrs.item_type, lib.Int32Type)
    ordered = pa.map_(attrs.key_field, attrs.item_field, keys_sorted=True)
    assert_type(ordered.keys_sorted, Literal[True])
    assert_type(ordered.key_type, lib.StringType)
    assert_type(ordered.item_type, lib.Int32Type)
    pa.map_(pa.string(), pa.int32(), key_sorted=True)  # E: no-matching-overload


def test_dictionary_encoding():
    dtype = pa.dictionary(pa.int8(), pa.string())
    assert_type(dtype.index_type, lib.Int8Type)
    assert_type(dtype.value_type, lib.StringType)
    assert_type(dtype.ordered, Literal[False])
    assert_type(pa.dictionary(pa.int16(), pa.string(), ordered=True).ordered, Literal[True])
    pa.dictionary(pa.float64(), pa.string())  # E: invalid-argument-type


def test_run_end_encoded():
    dtype = pa.run_end_encoded(pa.int32(), pa.float64())
    assert_type(dtype, pa.RunEndEncodedType[lib.Int32Type, lib.Float64Type])
    assert_type(dtype.run_end_type, lib.Int32Type)
    assert_type(dtype.value_type, lib.Float64Type)
    pa.run_end_encoded(pa.int8(), pa.string())  # E: invalid-argument-type


def test_struct_fields():
    dtype = pa.struct([pa.field("id", pa.int64()), ("name", pa.string())])
    assert_type(pa.struct({"id": pa.int32()}), pa.StructType)
    assert_type(dtype.names, list[str])
    assert_type(dtype.fields, list[pa.Field])
    assert_type(dtype["id"].type, pa.DataType)
    assert_type(dtype.field(1), pa.Field)
    assert_type(next(iter(dtype)), pa.Field)
    assert_type(dtype.get_all_field_indices("id"), list[int])
    assert_type(dtype.get_field_index("id"), int)


def test_union_modes():
    children = [pa.field("i", pa.int32()), pa.field("s", pa.string())]
    sparse = pa.sparse_union(children)
    dense = pa.dense_union(children, type_codes=[1, 2])
    assert_type(sparse.mode, Literal["sparse"])
    assert_type(dense.mode, Literal["dense"])
    assert_type(dense.type_codes, list[int])
    assert_type(dense.field(1), pa.Field)
    assert_type(sparse[0], pa.Field)
    assert_type(next(iter(dense)), pa.Field)
    assert_type(pa.union(children, mode="sparse"), pa.SparseUnionType)
    assert_type(pa.union(children, mode="dense"), pa.DenseUnionType)

    def accepts_union(u: pa.UnionType) -> Literal["sparse", "dense"]:
        return u.mode

    assert_type(accepts_union(sparse), Literal["sparse", "dense"])
    assert_type(accepts_union(dense), Literal["sparse", "dense"])
    pa.union(children, mode="other")  # E: no-matching-overload


def test_extension_factories():
    assert_type(pa.json_(pa.large_string()), pa.JsonType)
    assert_type(pa.uuid(), pa.UuidType)
    assert_type(pa.bool8(), pa.Bool8Type)
    opaque = pa.opaque(pa.binary(), "payload", "vendor")
    assert_type(opaque, pa.OpaqueType)
    assert_type(opaque.vendor_name, str)
    assert_type(opaque.type_name, str)
    assert_type(opaque.storage_type, pa.DataType)
    assert_type(opaque.extension_name, str)
    assert_type(pa.register_extension_type(opaque), None)
    assert_type(pa.unregister_extension_type(opaque.extension_name), None)
    pa.register_extension_type(pa.int32())  # E: invalid-argument-type


def test_tensor_extension():
    tensor = pa.fixed_shape_tensor(pa.float32(), [2, 3], dim_names=["x", "y"], permutation=[1, 0])
    assert_type(tensor, pa.FixedShapeTensorType[lib.Float32Type])
    assert_type(tensor.value_type, lib.Float32Type)
    assert_type(tensor.shape, list[int])
    assert_type(tensor.dim_names, list[str] | None)
    assert_type(tensor.permutation, list[int] | None)


def test_extension_storage():
    class Identifier(pa.ExtensionType):
        def __init__(self):
            super().__init__(pa.int64(), "custom.id")

        def __arrow_ext_serialize__(self) -> bytes:
            return b"id"

    dtype = Identifier()
    assert_type(dtype.__arrow_ext_class__(), type[pa.ExtensionArray])
    assert_type(dtype.__arrow_ext_scalar_class__(), type[pa.ExtensionScalar])
    assert_type(dtype.__arrow_ext_serialize__(), bytes)
    assert_type(Identifier.__arrow_ext_deserialize__(pa.int64(), b"id"), Identifier)
    assert_type(dtype.wrap_array(pa.array([1])), pa.ExtensionArray[pa.Int64Array])
    assert_type(dtype.wrap_array(pa.chunked_array([[1]])), pa.ChunkedArray[pa.ExtensionScalar])
    base_ext: pa.BaseExtensionType = dtype
    assert_type(base_ext.storage_type, pa.DataType)
    unknown = pa.UnknownExtensionType(pa.binary(), b"raw")
    assert_type(unknown, pa.UnknownExtensionType)
    pa.PyExtensionType(pa.int64())  # E: deprecated
