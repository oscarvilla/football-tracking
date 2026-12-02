# Working on this project with Claude Code

## The owner wants to UNDERSTAND this codebase, not just get it written
- Before changing code, explain the plan in plain language: what changes, in
  which stage, and why. Wait for agreement on anything non-trivial.
- Prefer small, reviewable steps (one function or one stage at a time) over
  large rewrites.
- When introducing a new concept (pitch control, smoothing filters,
  possession phases, BigQuery partitioning...), explain the idea and the
  trade-offs before the code.
- No exercises: do the work, then explain the decisions and what each metric
  means, so the owner can keep up with every component.
- Keep the module docstrings and `docs/PIPELINE.md` in sync with the code.
  They are the reference material; its "Decisions and metrics at a glance"
  section must cover every metric and decision.

## Conventions
- Stages: ingest → parse → transform → metrics. New logic goes in the stage it
  belongs to; `pipeline.py` only wires stages together.
- Coordinates: metres, origin at centre spot (kloppy `secondspectrum`).
  Orientation: `STATIC_HOME_AWAY` (home attacks +x both halves). Don't change
  these silently; many metrics depend on them.
- Every table has a clearly stated grain (see docs/PIPELINE.md). Long format.
- Raw data in `data/raw` is never modified.
- Every new metric gets a test on a tiny synthetic example with a known answer
  (see `test_team_shape_on_a_known_formation`).
- Use `uv` (`uv add`, `uv run`), never bare `pip`.

## Commands
- Tests: `uv run pytest -v`
- One match (25 fps, ~2 min, ~2 GB): `uv run python -m football_tracking.pipeline --match J03WPY`
  (add `--sample-rate 0.2` for 5 fps when memory is tight)
- Across matches (after the pipeline has run them): `uv run python -m football_tracking.compare`
