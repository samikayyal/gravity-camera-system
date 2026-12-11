# Repository instructions

## Python

Use `uv` for all Python work:
- Manage dependencies with `uv add <package>`.
- Run Python files with `uv run <file.py>`.
- Run Python tools with `uv run <tool>`.

## Scratch files

Create one-off helper scripts, bundle builders, temporary notes, drafts, and
review images under `.scratch/`. This directory is local and ignored by Git.
Keep maintained program code, tests, configuration, and durable documentation
in their normal project locations; keep training outputs and checkpoints in `runs/`.

## Recording data

Before extracting frames or reusing recordings, read [docs/data-info.md](docs/data-info.md)
for storage locations and prior sampling windows.

## GitHub workflow

- Ask for explicit approval before merging any pull request. Before starting a
  new issue, check for open PRs. If any are open, identify them and wait for
  the user's decision. Merge the approved PRs and update local `main` before
  starting the issue, unless the user directs otherwise.
- When a feature, bug fix, or comparable unit of work is complete, summarize
  the changes and ask whether to sync them to GitHub. Wait for explicit approval
  before fetching and integrating upstream changes, committing the in-scope
  work, and pushing the current branch. After pushing, verify that local
  `HEAD` matches the branch on GitHub. A turn ending is not a sync trigger.

## Agent skills

### Issue tracker

Track issues and specs in GitHub Issues. Before reading, creating, or updating tickets, read `docs/agents/issue-tracker.md`.

### Triage labels

Use the five default triage labels. Before triaging or applying a triage label, read `docs/agents/triage-labels.md`.

### Domain docs

Use a single-context layout: root `GLOSSARY.md` and `docs/adr/`. Before exploring the codebase, read `docs/agents/domain.md`.
