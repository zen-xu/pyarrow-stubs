"""Compare stubs and the installed wheel in both directions without calling Arrow APIs."""

import ast
import inspect
import keyword

from collections import defaultdict
from collections.abc import Iterator
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path
from pkgutil import iter_modules
from types import ModuleType

import pyarrow
import pytest


STUBS = Path(__file__).resolve().parents[2] / "pyarrow-stubs"


def _module(path: Path) -> str:
    parts = path.relative_to(STUBS).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(("pyarrow", *parts))


_Function = ast.FunctionDef | ast.AsyncFunctionDef


def _surface(path: Path) -> tuple[set[str], list[ast.stmt]]:
    """Follow the actual star imports, including lib's split Cython declarations."""
    nodes = ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
    names: set[str] = set()
    imports: set[str] = set()
    public: set[str] | None = None
    unavailable: set[str] = set()
    included: list[ast.stmt] = []
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id == "__all__":
                        public = set(ast.literal_eval(node.value))
                    elif not target.id.startswith("_"):
                        names.add(target.id)
        elif isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            assert node.level == 1 and node.module
            source = path.parent.joinpath(*node.module.split(".")).with_suffix(".pyi")
            exports, body = _surface(source)
            names.update(exports)
            included.extend(body)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # Partial wheels omit some backends re-exported by fs and dataset.
            if isinstance(node, ast.ImportFrom) and node.module:
                source_module = f"pyarrow.{node.module}" if node.level else node.module
                if (
                    source_module.startswith("pyarrow._")
                    and not source_module.startswith("pyarrow.__")
                    and find_spec(source_module) is None
                ):
                    unavailable.update(alias.asname or alias.name for alias in node.names)
                    continue
            for alias in node.names:
                imports.add(alias.asname or alias.name)
                if alias.asname == alias.name:
                    names.add(alias.name)
        elif isinstance(node, (ast.ClassDef, _Function)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if ast.unparse(node.annotation) != "TypeAlias":
                names.add(node.target.id)
    if public is not None:
        # A string in __all__ alone does not define the exported symbol.
        undefined = public - unavailable - names - imports
        assert not undefined, f"{path.name}: undefined exports {sorted(undefined)}"
        names = public - unavailable
    nodes.extend(included)
    return names, nodes


def _binding_errors(fn: _Function, runtime: object) -> Iterator[str]:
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
                if p.kind in (p.POSITIONAL_ONLY, p.VAR_POSITIONAL)
                or p.name in {"options", "memory_pool"}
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
        if not isinstance(node, (_Function, ast.ClassDef)) or node.name not in names:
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
                if isinstance(member, _Function)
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


def _public_names(module: ModuleType) -> Iterator[str]:
    if hasattr(module, "__all__"):
        yield from module.__all__
        return
    # Count definitions and public facades over native extensions, not arbitrary
    # implementation imports (e.g. Table in feather, or typing names).
    leaf = module.__name__.rsplit(".", 1)[-1]
    extension = f"pyarrow._{leaf}"
    package = hasattr(module, "__path__")
    for name, value in vars(module).items():
        if name.startswith("_") or keyword.iskeyword(name) or inspect.ismodule(value):
            continue
        origin = getattr(value, "__module__", "") or ""
        if (
            package
            or origin == module.__name__
            or origin == extension
            or (leaf == "fs" and origin.startswith("pyarrow._") and origin.endswith("fs"))
            or (leaf == "dataset" and origin.startswith("pyarrow._dataset_"))
            or (leaf == "dataset" and origin in {"pyarrow.compute", "pyarrow._compute"})
            or (leaf in {"ipc", "types", "benchmark"} and origin == "pyarrow.lib")
            or (leaf == "acero" and origin == "pyarrow._dataset")
        ):
            yield name


def _functions(nodes: list[ast.stmt]) -> dict[str, list[_Function]]:
    functions: dict[str, list[_Function]] = defaultdict(list)
    for node in nodes:
        if isinstance(node, _Function):
            functions[node.name].append(node)
        elif isinstance(node, ast.Assign):
            source = node.value
            if (
                isinstance(source, ast.Call)
                and isinstance(source.func, ast.Name)
                and source.func.id == "_clone_signature"
            ):
                source = source.args[0]
            if isinstance(source, ast.Name) and source.id in functions:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        functions[target.id] = functions[source.id]
    return functions


def _methods(cls: ast.ClassDef, classes: dict[str, ast.ClassDef]) -> dict[str, list[_Function]]:
    methods = _functions(cls.body)
    for base in cls.bases:
        if isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(base, ast.Name) and base.id in classes:
            for name, overloads in _methods(classes[base.id], classes).items():
                methods.setdefault(name, overloads)
    return methods


def _keyword_errors(name: str, runtime: object, overloads: list[_Function]) -> Iterator[str]:
    if not callable(runtime):
        return
    try:
        signature = inspect.signature(runtime)
    except (ValueError, TypeError):
        return
    # Ignore the *args, **kwargs docstring carriers, not the overloads they document.
    accepted = {a.arg for fn in overloads for a in fn.args.args + fn.args.kwonlyargs}
    for param in signature.parameters.values():
        if (
            param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
            and param.name not in {"self", "cls"}
            and param.name not in accepted
        ):
            yield f"{name}: missing keyword {param.name}"

    meta = getattr(runtime, "__arrow_compute_function__", None)
    if not meta or not meta["options_class"]:
        return
    # An options object or dict replaces the inlined constructor fields. Check
    # aliases against their own kernel, not just the signature they clone.
    for fn in overloads:
        args = fn.args
        if meta["arity"] is Ellipsis:
            if not args.vararg:
                continue
        elif len(args.posonlyargs) != meta["arity"]:
            continue
        if args.args or any(a.arg not in {"options", "memory_pool"} for a in args.kwonlyargs):
            continue
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if arg.arg != "options" or not arg.annotation:
                continue
            if meta["options_required"] and default is not None:
                continue
            types = {n.id for n in ast.walk(arg.annotation) if isinstance(n, ast.Name)}
            if {meta["options_class"], "dict"} <= types:
                return
    yield f"{name}: missing options-only call with {meta['options_class']} or dict"


def _reverse_errors(module: ModuleType, nodes: list[ast.stmt], names: set[str]) -> Iterator[str]:
    classes = {n.name: n for n in nodes if isinstance(n, ast.ClassDef)}
    functions = _functions(nodes)
    for name in _public_names(module):
        if (module.__name__, name) in {
            ("pyarrow.lib", "Decima32Array"),  # Upstream typo alongside Decimal32Array.
            ("pyarrow._compute", "RegisterUdf"),  # Internal Cython registration helper.
        }:
            continue
        if name not in names:
            yield f"{name} missing from stub"
            continue
        value = getattr(module, name)
        if name in functions:
            for fn in functions[name]:
                if fn.name != name:
                    for error in _binding_errors(fn, value):
                        yield f"{name} (alias of {fn.name}): {error}"
            yield from _keyword_errors(name, value, functions[name])
        elif hasattr(value, "__arrow_compute_function__"):
            yield f"{name} missing compute signature"
        elif name in classes and inspect.isclass(value):
            methods = _methods(classes[name], classes)
            # Only locally defined methods; inherited methods are checked on the base.
            for key, method in vars(value).items():
                if key.startswith("_") or not inspect.isroutine(method):
                    continue
                if key not in methods:
                    yield f"{name}.{key} missing from stub"
                else:
                    yield from _keyword_errors(f"{name}.{key}", getattr(value, key), methods[key])
            if "__init__" in methods:
                yield from _keyword_errors(name, value, methods["__init__"])


def _public_modules(directory: Path, prefix: str) -> Iterator[str]:
    # Do not import subpackages: their native dependencies can be optional.
    for info in iter_modules([str(directory)]):
        if info.name.startswith("_") or info.name in {"conftest", "tests", "vendored"}:
            continue
        # Linux wheels bundle Arrow link libraries alongside Python extensions.
        if info.name.startswith("libarrow") and (directory / f"{info.name}.so").is_file():
            continue
        module = f"{prefix}.{info.name}"
        yield module
        if info.ispkg:
            yield from _public_modules(directory / info.name, module)


_STUB_PATHS = sorted(
    p
    for p in STUBS.rglob("*.pyi")
    if p.name != "_stubs_typing.pyi" and p.parent.name != "__lib_pxi" and p.stat().st_size
)


def test_module_discovery_excludes_bundled_libraries(tmp_path: Path):
    for name in (
        "libarrow_python",
        "libarrow_python_flight",
        "libarrow_python_parquet_encryption",
    ):
        (tmp_path / f"{name}.so").touch()
    (tmp_path / f"lib{EXTENSION_SUFFIXES[0]}").touch()
    (tmp_path / f"gandiva{EXTENSION_SUFFIXES[-1]}").touch()
    (tmp_path / "libarrow_helpers.py").touch()
    assert set(_public_modules(tmp_path, "pyarrow")) == {
        "pyarrow.gandiva",
        "pyarrow.lib",
        "pyarrow.libarrow_helpers",
    }


def test_runtime_modules():
    # Starting only from *.pyi would never notice a missing module.
    stubs = {_module(p) for p in _STUB_PATHS}
    for directory in pyarrow.__path__:
        missing = set(_public_modules(Path(directory), pyarrow.__name__)) - stubs
        assert not missing, sorted(missing)


@pytest.mark.parametrize(
    "path",
    _STUB_PATHS,
    ids=lambda p: str(p.relative_to(STUBS)),
)
def test_stub_surface(path: Path):
    module = _module(path)
    try:
        runtime = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == "cffi" or (exc.name and exc.name.startswith("pyarrow._")):
            pytest.skip(str(exc))
        if module == exc.name == "pyarrow.gandiva":
            pytest.skip(str(exc))
        raise
    except ImportError as exc:
        if "not built with support for" in str(exc):
            pytest.skip(str(exc))
        raise
    names, nodes = _surface(path)
    if module == "pyarrow.lib":
        # Primitive dtype markers distinguish factories statically; all use DataType at runtime.
        for node in nodes:
            if (
                isinstance(node, ast.ClassDef)
                and len(node.bases) == 1
                and ast.unparse(node.bases[0]).startswith("_BasicDataType[")
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and node.body[0].value.value is Ellipsis
            ):
                names.discard(node.name)
    errors = list(_errors(runtime, nodes, names))
    errors.extend(_reverse_errors(runtime, nodes, names))
    assert not errors, "\n".join(errors)
