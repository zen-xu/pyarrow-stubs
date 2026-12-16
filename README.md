# pyarrow-stubs

Type annotations for [PyArrow](https://arrow.apache.org/docs/python/). The stubs help type checkers and editors infer Arrow types, suggest arguments, and flag invalid calls. Keep importing `pyarrow` in your code; there is no separate runtime API.

## Installation

Install the [PyPI release](https://pypi.org/project/pyarrow-stubs/) as a development dependency:

```sh
uv add --dev pyarrow-stubs
```

To use the latest stubs from the `main` branch:

```sh
uv add --dev 'pyarrow-stubs @ git+https://github.com/zen-xu/pyarrow-stubs.git@main'
```

## Example

`take` preserves the input container. A type checker can tell whether the result is an array, a table, or a record batch without a cast.

```python
from typing import assert_type

import pyarrow as pa
import pyarrow.compute as pc

names = pa.array(["Ada", "Lin", "Ken"])
people = pa.table({"name": names})

assert_type(pc.take(names, [2, 0]), pa.StringArray)
assert_type(pc.take(people, [2, 0]), pa.Table)
assert_type(pc.take(people.to_batches()[0], [2, 0]), pa.RecordBatch)
```

For compute functions such as `is_in`, pass configuration fields directly or supply an options object. Mixing the two raises `TypeError` at runtime, and the stubs reject it before the code runs.

```python
allowed = pa.array(["Ada", "Ken"])
options = pc.SetLookupOptions(allowed, skip_nulls=True)

mask = pc.is_in(names, options=options)
assert mask.equals(pc.is_in(names, value_set=allowed, skip_nulls=True))
assert pc.filter(people, mask).to_pydict() == {"name": ["Ada", "Ken"]}
```

## Development

From a checkout, use [uv](https://docs.astral.sh/uv/) to run the checks:

```sh
uv run --locked ty check
uv run --locked pytest tests/typing
uv run --locked pytest tests/runtime
```

- `tests/typing` checks inferred types with `assert_type` and expected diagnostics with `# E: rule-name`. Pytest sends these cases to `ty` without executing their bodies.
- `tests/runtime` calls the installed PyArrow package to check values, result types, and exceptions. It also compares the stubs with the installed API in both directions. Tests for optional extensions such as CUDA and Gandiva may be skipped when those extensions are unavailable.

When [reporting a typing issue](https://github.com/zen-xu/pyarrow-stubs/issues), include a minimal example and the expected and inferred types.
