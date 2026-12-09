# instructions

- A repository for polars-helpers: small helpers for polars DataFrames and LazyFrames, used as `import polars_helpers as plh`.
- Always respond in Japanese.
- This repository is in development (0.x); backward compatibility is NOT required.
  - NEVER add or keep compatibility layers, deprecated aliases, or re-exports for old names.
- Coding rules for every language (keeping the code easy to change): [.agents/docs/common/coding.md](.agents/docs/common/coding.md)

## Working tree

- NEVER edit, create, or delete tracked files on the local `main` branch unless the user explicitly asks for that edit on `main`.
  - Investigation-only requests are read-only: no file edits at all, except scratch files under `tmp/<task-name>/`.
  - If a code or doc change seems necessary, propose it and wait for instructions, or create a branch or worktree first.

## Python

- Always use `uv run -m`.
- NEVER use `python -m`.
- Coding rules (read both, in this order; the second takes precedence): [.agents/docs/common/python.md](.agents/docs/common/python.md), then [.agents/docs/python-polars-helpers.md](.agents/docs/python-polars-helpers.md)
- Changing the public API (`__all__` of `polars_helpers`), or what a helper takes or returns: [.agents/docs/public-api.md](.agents/docs/public-api.md)

## Tests

- Adding or changing tests (read both, in this order): [.agents/docs/common/testing.md](.agents/docs/common/testing.md), then [.agents/docs/testing-polars-helpers.md](.agents/docs/testing-polars-helpers.md)
- Running pytest (a targeted run, the Codex sandbox): [.agents/docs/common/pytest.md](.agents/docs/common/pytest.md)

### Verification commands

- Run lint: `uv run -m ruff check .`
- Run type check: `uv run -m pyright` (checks `src`)
- Run tests: `uv run -m pytest --tb=short -q`
- CI runs all three on every pull request to main, and the tests again with the lowest allowed Python and polars.

## Docs

- Writing READMEs and docs (read before editing any README.md, a file under docs/, AGENTS.md, or a file under .agents/docs/): [.agents/docs/common/docs.md](.agents/docs/common/docs.md)

## Github

- Commit: [.agents/docs/common/commit.md](.agents/docs/common/commit.md)
- NEVER include session URLs in pull request descriptions.
- Applications depend on this repository through a git source pinned by their `uv.lock`. A change that an application needs is merged here first; the application then runs `uv lock --upgrade-package polars-helpers` in its own pull request.

## Temporary files

- Create all temporary scripts and investigation files under `tmp/<task-name>/` at the repository root (one subdirectory per task), never directly in `tmp/`.
- When the task is complete, delete only the files you created, then the empty `tmp/<task-name>/` with `rmdir`. NEVER delete `tmp/` itself or other subdirectories: other agents may be using them.
