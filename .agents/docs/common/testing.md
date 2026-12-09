<!-- source: ribuka/ddviz/.agents/docs/common/testing.md @ f64daa26fd5b1a4fe30c2b3e13d3727139253d44 -->

# Writing tests

The rules of [coding.md](coding.md) apply to tests too; this file adds what is specific to writing tests.

## What to test

- Check behavior a caller can see (return values, files written, errors raised), not how the code gets there: a test must survive a refactor that keeps the behavior.
- NEVER assert on private helpers, call counts, or the order of internal steps unless that is the behavior under test.
- Test one behavior per test. When a test needs several unrelated assertions, split it.

## Choosing cases

Go through this checklist for each behavior, and write a case for every item that can happen:

- Zero, one, and many items (an empty list, a single line, a file of many lines).
- Null and missing values (a missing key, an empty field, a value that is absent in some rows only).
- Special numbers: NaN, positive and negative infinity, negative numbers, and zero.
- Limits: one below the limit, the limit itself, and one above it (a name of 254, 255, and 256 characters when 255 is allowed).
- Invalid input and failure paths: wrong types, malformed text (`2024-02-30`), a file that does not exist or cannot be read; check the error the caller gets.
- Duplicates and order: repeated values, input already sorted, reversed, and unsorted; ties.
- Long strings and non-ASCII text (accented letters, CJK characters, emoji, a right-to-left script).
- Boundaries of chunked processing: when the code reads or processes data in parts, use input that crosses a boundary and input that ends exactly on one (shrink the chunk size in the test so a small input has several parts).

## Expected values

- NEVER copy the implementation's computation into the test to get the expected value: it repeats the same mistake.
- Compare with a small example worked out by hand (`mean([1, 2, 6]) == 3`), or with a value from a different, plain method, which may be slow (sum every row one by one to check a sum computed over chunks).
- Write the expected value as a literal when it is short; derive it in the test only by the plain method.

## Determinism

- NEVER wait a fixed time (a sleep) for something to happen. Wait for the state itself: poll the condition with a timeout, or wait on the event that signals it.
- Drive logic that depends on elapsed time with a fake or injected clock, and advance it in the test; do not let the test take real time.
- Fix the seed of every random generator a test uses.
- Keep results independent of the environment: fonts, the GPU, the time zone, the locale, free memory, the number of CPUs. Set what the code reads (the time zone, the locale) explicitly, or compare with a margin that holds on every machine.

## Isolation and cleanup

- Stop or wait for every process, thread, and asynchronous task a test starts before the test ends; a leftover one can fail a later test or the whole run.
- Put temporary files in a temporary directory of the test's own, never in the working directory or a shared location.
- NEVER depend on the order tests run in, or on another test running at the same time: each test sets up what it needs.

## Fixing a bug

- First write a test that fails because of the bug, and run it to see it fail for that reason.
- Then fix the bug, and see the same test pass.

## Names and docstrings

- Name a test after the behavior it checks, written as a sentence: `test_an_empty_file_gives_no_rows`, not `test_parse_2`.
- State in the docstring what the test expects, including why when it is not obvious.

## Flaky tests

- NEVER make a flaky test pass by loosening its check, raising a timeout without a reason, or rerunning it until it passes.
- Report it with the failed test's name, the conditions (machine, load, parallel run), and the steps to reproduce it; then find the cause.
