from collections.abc import Callable
from typing import Protocol

from ._compute import Expression
from .lib import Buffer, RecordBatchReader, Schema, Table, _Weakrefable

class _ProtobufMessage(Protocol):
    def SerializeToString(self) -> bytes: ...  # noqa: N802

def run_query(
    plan: Buffer | bytes | memoryview,
    *,
    table_provider: Callable[[list[str], Schema], Table] | None = None,
    use_threads: bool = True,
) -> RecordBatchReader: ...
def _parse_json_plan(plan: bytes) -> Buffer: ...

class SubstraitSchema:
    schema: memoryview
    expression: memoryview
    def __init__(self, schema: memoryview, expression: memoryview) -> None: ...
    def to_pysubstrait(self) -> _ProtobufMessage: ...

def serialize_schema(schema: Schema) -> SubstraitSchema: ...
def deserialize_schema(buf: Buffer | bytes | memoryview | SubstraitSchema) -> Schema: ...
def serialize_expressions(
    exprs: list[Expression],
    names: list[str],
    schema: Schema,
    *,
    allow_arrow_extensions: bool = False,
) -> memoryview: ...

class BoundExpressions(_Weakrefable):
    @property
    def schema(self) -> Schema: ...
    @property
    def expressions(self) -> dict[str, Expression]: ...
    @classmethod
    def from_substrait(
        cls, message: Buffer | bytes | memoryview | _ProtobufMessage
    ) -> BoundExpressions: ...

def deserialize_expressions(buf: Buffer | bytes | memoryview) -> BoundExpressions: ...
def get_supported_functions() -> list[str]: ...
