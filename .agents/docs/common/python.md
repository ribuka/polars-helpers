<!-- source: ribuka/ddviz/.agents/docs/common/python.md @ f64daa26fd5b1a4fe30c2b3e13d3727139253d44 -->

# Python coding

Follow [coding.md](coding.md) first; this file adds what is specific to Python.

## Rules

- Add docstrings for all functions and classes with NumPy style.
- Add type hints for all function parameters and return types.

## Structure

- State each module's responsibility in its module docstring.
- Keep `__init__.py` files to a docstring. NEVER re-export names from them: importing the package would then load every module behind those names, with their dependencies.

## Lint

- ruff checks the limits of coding.md (C901, PLR0912, PLR0915) with the values in `pyproject.toml`, and fails on a stale `noqa` (RUF100). Existing debt is marked `# noqa: <codes>` on the `def` line.
- ty checks types with the rules not turned off in `pyproject.toml` (`[tool.ty.rules]`). NEVER turn a rule off to pass new code. A line that must pass gets `# ty: ignore[<rule>]` with a comment above saying why; a stale one fails (`unused-ignore-comment`).
- ruff also flags unused arguments (ARG; not in tests, where pytest passes fixtures). An argument a caller's signature requires stays, with `# noqa: ARG001 - <why>`.

## Tests

- Before adding a helper or fixture, search the `conftest.py` files under `tests/` and the test file you are editing.
- Share setup through pytest fixtures scoped as narrowly as the tests that use them.
