# Contribution Guide

Thank you for contributing to this project! This document explains how to propose changes, report issues, and collaborate effectively.

## Table of Contents

- Purpose
- How to contribute
- Reporting a bug
- Proposing a feature
- Branching and naming
- Commit conventions
- Pull requests
- Tests and CI
- Code review
- Team rules
- Questions / Contact

## Purpose

This guide helps contributors provide consistent, easy-to-review contributions.

## How to contribute

1. Open an issue if needed to discuss significant changes.
2. Create a dedicated branch (see Branching section).
3. Make clear, atomic commits.
4. Open a Pull Request (PR) describing the purpose and changes.

## Reporting a bug

- Check if the bug already exists in the issues.
- If not, open an issue including:
  - Clear title
  - Description of expected vs actual behavior
  - Steps to reproduce
  - Environment (OS, Python version, dependencies)
  - Logs or screenshots if relevant

## Proposing a feature

- Open a "Feature" issue describing the motivation, use cases, and proposed implementation if possible.
- Wait for discussion/approval before implementing (except for small obvious improvements).

## Branching and naming

Use clear branches off `main` (or the project’s primary branch):

- `feature/<short-description>` for new features
- `fix/<short-description>` for bug fixes
- `chore/<short-description>` for non-functional tasks (docs, CI)

Example: `feature/auth-add-2fa`.

## Commit conventions

We recommend using Conventional Commits:

- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation
- `chore:` maintenance tasks

Example: `feat: add CSV export for reports`

## Pull requests

For each PR:

- Base it on the appropriate branch (`dev` for daily work, `main` for milestones).
- Add a clear description of the problem and the solution.
- Reference related issues (e.g. `Fixes #12`).
- Include testing instructions.
- Ensure tests and linters pass.

PR checklist:

- [ ] Code follows project conventions
- [ ] Tests added/updated if needed
- [ ] Documentation updated if needed
- [ ] CI shows no warnings or errors

## Tests and CI

- Run the test suite locally before opening a PR.
- Document any steps required to run tests.

Useful commands:

```bash
# install dependencies
pip install -r requirements.txt

```

## Code review

- PRs should be reviewed by at least one maintainer.
- Be open to feedback and respond to comments.

## Team rules

We are a team of 5 working on the same repo. Clear rules prevent conflicts and chaos.

### Branch structure

```
main          → Stable final releases only (milestones)
  └── dev     → Shared integration branch — daily merges happen here
       ├── feature/yourname-description
       ├── fix/description-of-bug
       └── exp/yourname-experiment
```

More detailed illustration:

```
main        → Stable final releases only (milestones)
  |
  └── dev   → Shared integration branch (daily work)
       |
       ├── feature/
       │     ├── pipeline/
       │     │     ├── feature/pipeline-loader
       │     │     └── feature/pipeline-features
       │     ├── baseline/
       │     │     ├── feature/baseline-tabular
       │     │     └── feature/baseline-relational
       │     └── gnn/
       │           ├── feature/gnn-prototype
       │           └── feature/gnn-clean
       |
       ├── exp/
       │     ├── exp/ablation-remove-relations
       │     ├── exp/temporal-window-test
       │     └── exp/baseline-vs-gnn
       |
       ├── fix/
       │     ├── fix/loader-missing-values
       │     └── fix/temporal-split-bug
       |
       └── docs/
             ├── docs/report
             └── docs/slides
```

### The 5 golden rules

- **🚫 Never push directly to `main`** — even for "just a small fix".
- **🚫 Never push directly to `dev`** — always use a branch + PR.
- **✅ Every PR to `dev` requires 1 review** from another team member.
- **✅ `main` ← `dev`** only at milestones, collectively approved (2+ reviews).
- **✅ If a PR is pending > 24h without review**, the phase lead follows up on WhatsApp.

### Branch naming convention

Always prefix with your first name (so we know who works on what):

```
feature/alice-lightgbm-baseline
fix/bob-relBench-missing-values
exp/charlie-gcn-test
docs/david-report-intro
```

### Commit convention

Simple format: `type: short message in French or English`

```
feat: add LightGBM baseline with temporal splits
fix: handle NaN in RelBench loader
exp: test GCN on amazon dataset
docs: draft introduction section
refactor: clean pipeline code
chore: update requirements.txt
```

### Pull request template

Copy-paste this template for every new PR (also located in `.github/`):

```markdown
## 🎯 What this PR does
<!-- 1-2 sentences max -->

## 📝 Main changes
- 
- 

## ✅ I have verified that...
- [ ] Code runs without errors locally
- [ ] I tested on a small subset of data
- [ ] No credentials / API keys in the code
- [ ] Branch name follows the convention

## 💬 Review notes
<!-- Anything specific to check? -->
```

### Review process

1. Open a PR → post the link in the WhatsApp group: `[PR] @someone can you review? link`
2. The reviewer has **24h** to review (or to say they're unavailable).
3. If no review within 24h → anyone may pick it up.
4. **Reviews must be kind**: comment on code, not people.
5. After approval → the PR author performs the merge.

## Security / Vulnerabilities

For security vulnerabilities, contact a maintainer directly instead of opening a public issue.

## Questions / Contact

For questions, open an issue or contact the maintainers listed in the `README.md`.

Thanks for your help — welcome to the contributors!

