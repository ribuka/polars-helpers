<!-- source: ribuka/ddviz/.agents/docs/common/docs.md @ f64daa26fd5b1a4fe30c2b3e13d3727139253d44 -->

# Docs

Rules for writing READMEs, `docs/`, and agent docs (`AGENTS.md`, `.agents/docs/`).

- A repository's own rules for a specific document (for example, a decision log) take precedence over this file.

## Root README

- Write only three things:
  - What it is: one or two sentences.
  - How to try it: a Quickstart of commands the reader can copy and run.
  - Where the details are: a list of links into `docs/`.
- Keep a section in the root README only if a first-time reader needs it in their first five minutes. Move the rest to `docs/`.
- NEVER write specification-level detail in the root README: option lists, edge cases, design reasons, measurements.
- AVOID decorations (banner images, rows of badges, language bars) that push the Quickstart down.

Template:

````markdown
# <name>

<One sentence: what it is and who it is for.>

## Quickstart

```bash
# Install
<install command>
# Run it on a sample
<run command>
```

## Docs

- [Install and build](docs/install.md): requirements, building from source
- [Configuration](docs/config.md): every setting and its default
````

## docs/

- Write one file per topic: `docs/<topic>.md`, or `docs/<topic>/README.md` when the topic needs several files.
- Start each file with one line stating what it covers.
- Write each link with what the reader finds there, not the bare file name: `[Configuration](docs/config.md): every setting and its default`.
- NEVER copy a summary of a linked file back into the README or another doc. Link to it.

## Usage examples

- Show usage as code blocks the reader can copy and run, not as prose.
- Put explanations inside the block as comments (`# ...`), not in paragraphs around it.
- Order the commands so that running them from top to bottom works.
- Mark the parts the reader must replace as `<placeholders>`.
- Show output only when the reader needs it to tell success from failure, and keep it short.
- Write a conditional step as "when X, run Y", with the exact command:

```markdown
- When you change the grammar file, run `just gen-grammar <lang>`.
```

## Style

- Write in bullet lists: one point per bullet, one line where possible.
- Use a paragraph only for a reason that bullets cannot carry.
- Use a table for a list of files, options, or commands that share the same columns.
- In docs for agents, start a rule with `ALWAYS`, `NEVER`, `PREFER`, or `AVOID` when its strength matters.

## One place per fact

- Write each fact in one place, and link to it from everywhere else.
- Put a detail next to what it is about: a rule for one directory goes in that directory's README or `AGENTS.md`, not in the root.
- When the same fact is in two places, keep the one nearest to what it is about and replace the other with a link.

## Agent docs

- Keep `AGENTS.md` to the rules that apply to every task, plus links to the rest.
- Put a rule that applies only to some tasks in `.agents/docs/<topic>.md`, and link it from `AGENTS.md`.
- State in each link when to read the file. Agents open a linked file only when they judge that the task needs it:

```markdown
- Writing READMEs and docs (read before editing any README.md or a file under docs/): [.agents/docs/common/docs.md](.agents/docs/common/docs.md)
```

- Link files with plain Markdown links, not `@` imports. Claude Code loads an `@` import into every session.
- Make tool-specific files only point to `AGENTS.md`: `CLAUDE.md` holds the single line `@AGENTS.md`.
