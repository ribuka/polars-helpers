# Python coding for polars-helpers

Follow [common/python.md](common/python.md) first; this file adds what is specific to polars-helpers, and its rules take precedence over the common files.

## Helpers

- Accept both `pl.DataFrame` and `pl.LazyFrame` where the helper can.
- NEVER collect a whole `LazyFrame` just to read its schema or shape.
- NEVER repeat "polars" in a function name (`get_shape`, not a `get_shape_...polars` variant): the package name already says it.

## Packages

- The package imports only the standard library and polars.
- `polars_helpers/__init__.py` re-exports the public API (`__all__`) lazily, so that users call `plh.<name>`.
  - This overrides "Keep `__init__.py` files to a docstring" in [common/python.md](common/python.md) and "NEVER add modules that only re-export" in [common/coding.md](common/coding.md).
  - Keep it to the fixed table of each public name's module, the `__getattr__` that imports the module on first use, `__dir__`, the module class that keeps a public name in place of the module of the same name (`merge`), and the same names imported explicitly under `if TYPE_CHECKING:` for pyright and completion.
  - NEVER import polars, or a module that imports polars, at its top level.
- `import polars_helpers` and `import polars_helpers.utils` do not import polars: applications use `utils` in processes that do not load polars.
- `polars_helpers.utils` holds helpers that do not depend on polars (e.g. `natural_keys`, `list_parquet_files`); its `__init__.py` re-exports them explicitly (`__all__`).
  - They are not re-exported from the top level.
  - This is the one exception to the ban on catch-all `utils` modules in [common/coding.md](common/coding.md): put nothing there that depends on polars.

## Lint and type check

- The ruff rules in the "Lint" section of [common/python.md](common/python.md) apply as written.
- The type checker is pyright (`[tool.pyright]`, checks `src`), not ty: read the ty rules there as pyright rules. A line that must pass gets `# pyright: ignore[<rule>]` with a comment above saying why.

## Dependencies

- The lower bound of `polars` in `pyproject.toml` is the oldest version the CI `test-lowest` job tests. Raise it when a helper starts to need a newer polars API, and state why in the comment above it.
- The lower bound of `requires-python` in `pyproject.toml` is the Python version the CI `test-lowest` job tests. Raise it when the code starts to need newer Python syntax or standard library features.
