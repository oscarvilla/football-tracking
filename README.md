# football-tracking

A pipeline for football **tracking + event data**, starting with the open
IDSSE dataset (7 Bundesliga / 2. Bundesliga 2022/23 matches, official DFL
TRACAB tracking at 25 fps, CC-BY 4.0) and built on
[kloppy](https://kloppy.pysport.org), so other providers (SkillCorner, PFF,
Metrica) can be plugged in later.

**Start here → [`docs/PIPELINE.md`](docs/PIPELINE.md)**: how each stage works,
why each decision was made, and what each metric means.

## Quickstart (laptop)

```bash
# 1. Install uv (once): https://docs.astral.sh/uv/getting-started/installation/
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux
# Windows (PowerShell): irm https://astral.sh/uv/install.ps1 | iex

# 2. Install dependencies (creates .venv with the exact locked versions)
cd football-tracking
uv sync

# 3. Check everything works (offline, ~1 s)
uv run pytest -v

# 4. Run one match at 25 fps (~2 min, ~2 GB RAM): the first run downloads a few hundred MB of XML
uv run python -m football_tracking.pipeline --match J03WPY
#    tight on memory? --sample-rate 0.2 (5 fps, ~0.9 GB)

# 5. After running several matches: one table per grain across them (~5 s)
uv run python -m football_tracking.compare
```

Outputs:

```
data/raw/idsse/                    raw DFL XML (downloaded once)
data/processed/J03WPY/*.parquet    players, frames, positions, events
data/outputs/J03WPY/               physical_summary.csv, team_shape_summary.csv,
                                   team_shape_by_third.csv, space_control_summary.csv,
                                   space_control_by_ball_third.csv, space_control.parquet,
                                   passes.parquet, pass_summary.csv, pass_summary_players.csv,
                                   frame plots
data/outputs/comparison/           matches.csv, team_match.csv, team_match_phase.csv,
                                   player_match.csv (every match run, side by side)
```

## Layout

```
src/football_tracking/
  config.py      paths, match list, thresholds
  ingest.py      Stage 1: download raw files
  parse.py       Stage 2: XML -> match meta + wide tracking table (metres, home attacks +x), match info
  transform.py   Stage 3: tidy tables + velocity/speed + event clock
  event_sync.py  Stage 3: every event on its tracking frame (ELASTIC)
  sync/          ELASTIC event-tracking synchroniser (MPL-2.0, from Kim et al. 2026)
  metrics.py     Stage 4: physical summary, team shape
  space_control.py  Stage 4: share of each third each team controls (pitch control)
  passes.py      Stage 4: pressure on the passer, pass probability from pitch control
  compare.py     Stage 4, across matches: the tables a dashboard reads
  physics/       pitch control engine in JAX (from KineticPitch-JAX)
  plots.py       draw a frame on a pitch
  pipeline.py    runs the stages in order (CLI)
tests/           facts the pipeline relies on (run with pytest)
analysis/        one-off investigations behind the docs (not pipeline stages)
docs/            PIPELINE.md, the learning guide; INSIGHTS.md, what the data shows
```

## Data licence

IDSSE: Bassek, M., Rein, R., Weber, H. & Memmert, D. *An integrated dataset of
spatiotemporal and event data in elite soccer.* Sci Data 12, 195 (2025).
https://doi.org/10.1038/s41597-025-04505-y, CC-BY 4.0. Credit it in anything
you publish.
