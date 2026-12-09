<!-- source: ribuka/ddviz/.agents/docs/common/pytest.md @ f64daa26fd5b1a4fe30c2b3e13d3727139253d44 -->

# Pytest execution

## Mandatory

- Run pytest only outside the Codex Windows sandbox.
- Request out-of-sandbox execution before the first pytest run; do not try it in the sandbox first.
- If out-of-sandbox execution is unavailable or denied, do not run pytest; report it instead.
- NEVER change pytest temp-directory settings or test code merely to work around sandbox permission errors.

## Command

- Use `pytest <test-path>` for a targeted run (one file or `-k`), without `-n`: starting the xdist workers makes a small run slower, and `-s` and `--pdb` do not work under xdist.
  - When you pass several files, keep the files of one directory together (or pass the directory itself).
  - Reason: if a file from another directory sits between two files of one directory, pytest (verified with 9.1.1) does not give the later file the fixtures of that directory's `conftest.py`, and its tests fail with `fixture '<name>' not found`. This is pytest's behavior, not a bug in the test.
  - Example: run `tests/a/test_x.py tests/a/test_y.py tests/test_top.py`, not `tests/a/test_x.py tests/test_top.py tests/a/test_y.py`.
