from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc

from typing_extensions import assert_type


if TYPE_CHECKING:
    import pyarrow.acero as ac


def test_declaration_pipeline():
    table = pa.table({"key": [1, 2], "value": [5, 9]})
    source = ac.Declaration("table_source", ac.TableSourceNodeOptions(table))
    reader_source = ac.Declaration(
        "record_batch_reader_source", ac.RecordBatchReaderSourceNodeOptions(table.to_reader())
    )
    assert_type(reader_source, ac.Declaration)
    value = pc.field("value")
    filtered = ac.Declaration("filter", ac.FilterNodeOptions(value > 0), inputs=[source])
    projected = ac.ProjectNodeOptions([pc.field("key"), value * 2], names=["key", "double"])
    aggregation = ac.AggregateNodeOptions(
        [
            ("double", "hash_sum", pc.ScalarAggregateOptions(), "total"),
            ([], "hash_count_all", None, "rows"),
        ],
        keys=[pc.field("key")],
    )
    order = ac.OrderByNodeOptions([(pc.field("total"), "descending")], null_placement=None)
    pipeline = ac.Declaration.from_sequence(
        [
            filtered,
            ac.Declaration("project", projected),
            ac.Declaration("aggregate", aggregation),
            ac.Declaration("order_by", order),
        ]
    )
    assert_type(pipeline, ac.Declaration)
    assert_type(pipeline.to_table(use_threads=False), pa.Table)
    assert_type(pipeline.to_reader(), pa.RecordBatchReader)
    assert_type(pipeline.to_reader().read_next_batch(), pa.RecordBatch)
    ac.Declaration("table_source", table)  # E: invalid-argument-type
    ac.FilterNodeOptions(pa.array([True]))  # E: invalid-argument-type
    ac.ProjectNodeOptions(["key"])  # E: invalid-argument-type
    ac.OrderByNodeOptions([("total", "desc")])  # E: invalid-argument-type
    ac.AggregateNodeOptions([("total", "sum", True, "sum")])  # E: invalid-argument-type


def test_join_nodes():
    def source(name: str) -> ac.Declaration:
        table = pa.table({"t": [1], "id": [2], name: [3]})
        return ac.Declaration("table_source", ac.TableSourceNodeOptions(table))

    def join(factory: str, options: ac.ExecNodeOptions) -> pa.Table:
        return ac.Declaration(factory, options, [source("a"), source("b")]).to_table()

    hash_join = ac.HashJoinNodeOptions(
        "left outer",
        "id",
        [pc.field("id")],
        left_output=["a"],
        right_output=[pc.field("b")],
        output_suffix_for_left="_l",
        output_suffix_for_right="_r",
        filter_expression=pc.field("a") > 0,
    )
    asof = ac.AsofJoinNodeOptions("t", [pc.field("id")], pc.field("t"), "id", tolerance=-1)
    assert_type(join("hashjoin", hash_join), pa.Table)
    assert_type(join("asofjoin", asof), pa.Table)
    ac.HashJoinNodeOptions("cross", "id", "id")  # E: invalid-argument-type
    ac.AsofJoinNodeOptions("t", [], "t", [], tolerance="1s")  # E: invalid-argument-type
