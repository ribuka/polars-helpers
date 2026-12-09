# Public API of polars-helpers

Rules for changing the public API (`__all__` of `polars_helpers`): adding, renaming, or removing a helper, or changing its arguments or behavior.

- Update these in the same change:
  - `README.md`: the API table, which links each public name to its page.
  - `docs/<name>.md` of each helper the change affects.
  - The tests, including `tests/test_public_api.py`, which lists every name of `__all__`.
- `tests/test_docs.py` runs the Python examples of `docs/*.md`, compares their output with the `text` block after each, and checks that the API table of `README.md` links every public name to its page.
- NEVER keep the old name as a deprecated alias or re-export: backward compatibility is not required while the version is 0.x.
