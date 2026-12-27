# Submission template: Pi on Claude Opus 5.5

A working entry for the Physical-Engineering’s Last Exam harness competition: the [Pi](https://github.com/badlogic/pi-mono) coding agent calling `google-cloud/claude-opus-5-5`.

## Use it

1. Click **Use this template**. Public works. Make it private if you add a `.env` with API keys or want to keep your code to yourself, and install the [PLE-submission](https://github.com/apps/ple-submission) app on it.
2. Clone it next to the competition repository and set `name` in `submission.yaml`.
3. From the competition repository, check the entry and run the dev set (a `google-cloud` model needs a local proxy, see `docs/models.md`):
   ```bash
   uv run python -m kit check ../your-repo
   uv run python eval/run.py ../your-repo     # writes artifacts/
   ```
4. Commit everything, `artifacts/` included, push, and submit the commit on the competition site.

`artifacts/` already holds a dev-set run of Pi on Claude Opus 5.5 over all 29 dev tasks, so the template can be submitted unchanged. Once you change anything, `name` included, step 3 replaces it with your harness's run.

## Files

| File | Purpose |
|---|---|
| `submission.yaml` | The model, and the install and start commands |
| `serve.py` | The WebSocket endpoint: hands each task to `harness.solve` |
| `harness.py` | Runs Pi on each task. Edit `NOTE` (prompt), `THINKING`, or `UNKNOWN_MODEL` (limits for a model Pi doesn't know) |
| `task-tools.ts` | Points Pi's `read`, `write`, `edit` and `bash` tools at the task container |
| `taskbridge.py` | The competition protocol |
| `package.json`, `package-lock.json` | Pi 1.1.0 and every package it uses, pinned. To upgrade, edit `package.json`, run `npm install --package-lock-only`, commit both |
| `artifacts/` | The dev-set artifacts the portal grades, one folder per dev task |
| `AGENTS.md` | The full rules, for a coding agent working on your entry |

## VERAN modifications (2026-12-28)

Based on the official template above. Changes, all in `harness.py` plus the
entry name `veran-plan-verify` in `submission.yaml`:

- Rewritten system note: plan first (deliverable list with exact paths),
  ship a complete draft of every deliverable early, compute in code with
  explicit units and a second derivation of headline numbers, cite only
  sources actually opened, verify deliverables from disk before finishing,
  retry with a different route on tool/format failure.
- Independent verify-and-fix pass: ~30% of the task budget is reserved; a
  fresh Pi session re-reads the instruction, inspects deliverables on
  disk, recomputes headline numbers, and fixes in place.
- One automatic retry if the model never replies.

Disclosure: `artifacts/` is the official template's Pi + Claude Opus 5.5
dev run (mean reward 0.491 over 29 tasks), not a rerun of the modified
harness. We had no Docker daemon or model endpoint available locally to
rerun the dev set (`kit validate` and `kit artifacts` pass; full
`kit check` needs Docker). The modifications are process controls aimed at
the baseline's four zero-score tasks (two with no deliverable file).
