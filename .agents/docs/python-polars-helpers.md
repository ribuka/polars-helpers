# Python coding for polars-helpers

Follow [common/python.md](common/python.md) first; this file adds what is specific to polars-helpers, and its rules take precedence over the common files.

## Helpers

- Accept both `pl.DataFrame` and `pl.LazyFrame` where the helper can.
- NEVER collect a whole `LazyFrame` just to read its schema or shape.
- NEVER repeat "polars" in a function name (`get_shape`, not a `get_shape_...polars` variant): the package name already says it.

## Packages

- The package imports only the standard library and polars.
- `polars_helpers/__init__.py` re-exports the public API explicitly (`__all__`), so that users call `plh.<name>`.
  - This overrides "Keep `__init__.py` files to a docstring" in [common/python.md](common/python.md) and "NEVER add modules that only re-export" in [common/coding.md](common/coding.md).
  - Keep it a thin, explicit re-export: no logic.
- `polars_helpers.utils` holds helpers that do not depend on polars (e.g. `natural_keys`); its `__init__.py` re-exports them the same way.
  - They are not re-exported from the top level.
  - This is the one exception to the ban on catch-all `utils` modules in [common/coding.md](common/coding.md): put nothing there that depends on polars.

## Lint and type check

- The "Lint" section of [common/python.md](common/python.md) does not apply here:
  - ruff runs the rules in `[tool.ruff.lint]` of `pyproject.toml`; the complexity limits (C901, PLR0912, PLR0915), ARG, and RUF100 are not turned on.
  - The type checker is pyright (`[tool.pyright]`, checks `src`), not ty. A line that must pass gets `# pyright: ignore[<rule>]` with a comment above saying why.

## Dependencies

- The lower bound of `polars` in `pyproject.toml` is the oldest version the CI `test-lowest` job tests. Raise it when a helper starts to need a newer polars API, and state why in the comment above it.
- The lower bound of `requires-python` in `pyproject.toml` is the Python version the CI `test-lowest` job tests. Raise it when the code starts to need newer Python syntax or standard library features.
