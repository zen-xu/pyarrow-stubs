"""Compare declared APIs to the installed wheel without invoking arbitrary Arrow functions."""

import ast
import inspect

from collections.abc import Iterator
from importlib import import_module
from pathlib import Path

import pytest


STUBS = Path(__file__).resolve().parents[2] / "pyarrow-stubs"


def _module(path: Path) -> str:
    parts = path.relative_to(STUBS).with_suffix("").parts
    if parts[0] == "__lib_pxi":
        return "pyarrow.lib"
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(("pyarrow", *parts))


def _exports(tree: ast.Module) -> set[str]:
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
        if isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names if alias.asname == alias.name)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if ast.unparse(node.annotation) != "TypeAlias":
                names.add(node.target.id)
    return names


def _binding_errors(fn: ast.FunctionDef, runtime: object) -> Iterator[str]:
    if not callable(runtime):
        yield "expected a callable"
        return
    try:
        signature = inspect.signature(runtime)
    except (ValueError, TypeError):
        # Some compiled callables have no Python signature.
        return
    args = fn.args
    positional = args.posonlyargs + args.args
    if positional and (positional[0].arg == "cls" or fn.name == "__init__"):
        positional = positional[1:]
    if args.vararg and args.kwarg and not args.kwonlyargs:
        # The docstring carrier after a group of overloads is not a call contract.
        return
    required = len(positional) - len(args.defaults)
    keywords = {arg.arg: None for arg in args.kwonlyargs}
    required_keywords = {
        arg.arg: None for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is None
    }
    # Generated compute signatures inline the options constructor. Supplying
    # options= replaces those fields, but the positional kernel inputs remain required.
    if "options" in required_keywords and hasattr(runtime, "__arrow_compute_function__"):
        signature = signature.replace(
            parameters=[
                p
                for p in signature.parameters.values()
                if p.kind == p.POSITIONAL_ONLY or p.name in {"options", "memory_pool"}
            ]
        )
    prefix = sum(arg in args.posonlyargs or arg.arg == "self" for arg in positional)
    try:
        signature.bind(*([None] * required), **required_keywords)
        signature.bind(*([None] * len(positional)), **keywords)
        keywords.update((arg.arg, None) for arg in positional[prefix:])
        signature.bind(*([None] * prefix), **keywords)
    except TypeError as exc:
        yield str(exc)


def _errors(owner: object, nodes: list[ast.stmt], names: set[str]) -> Iterator[str]:
    for node in nodes:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name not in names:
            continue
        name = node.name
        if not hasattr(owner, name):
            continue  # Report missing names once, even for overloaded functions.
        value = owner if name == "__init__" else getattr(owner, name)
        if isinstance(node, ast.ClassDef):
            if not inspect.isclass(value):
                yield f"{name} is not a class"
                continue
            members = {
                member.name
                for member in node.body
                if isinstance(member, ast.FunctionDef)
                and (member.name == "__init__" or not member.name.startswith("_"))
            }
            for error in _errors(value, node.body, members):
                yield f"{name}.{error}"
        elif any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list):
            if inspect.isroutine(value):
                yield f"{name} is a method, expected a property"
        elif not any(
            isinstance(d, ast.Attribute) and d.attr == "setter" for d in node.decorator_list
        ):
            for error in _binding_errors(node, value):
                yield f"{name}:{node.lineno}: {error}"
    for name in sorted(names):
        if not name.startswith("_") and not hasattr(owner, name):
            yield f"{name} missing"


@pytest.mark.parametrize(
    "path",
    sorted(p for p in STUBS.rglob("*.pyi") if p.name != "_stubs_typing.pyi" and p.stat().st_size),
    ids=lambda p: str(p.relative_to(STUBS)),
)
def test_stub_surface(path: Path):
    module = _module(path)
    if module in {"pyarrow.cuda", "pyarrow._cuda", "pyarrow.gandiva"}:
        pytest.importorskip(module, exc_type=ModuleNotFoundError)
    runtime = import_module(module)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = _exports(tree)
    if module == "pyarrow.lib":
        # Primitive dtype markers distinguish factories statically; all use DataType at runtime.
        for node in tree.body:
            if (
                isinstance(node, ast.ClassDef)
                and len(node.bases) == 1
                and ast.unparse(node.bases[0]).startswith("_BasicDataType[")
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and node.body[0].value.value is Ellipsis
            ):
                names.discard(node.name)
    errors = list(_errors(runtime, tree.body, names))
    assert not errors, "\n".join(errors)
