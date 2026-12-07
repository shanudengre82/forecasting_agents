# Regularity Agent

- **Class:** `RegularityAgent` (`src/fcagents/agents/regularity_agent.py`)
- **Stage / Page:** `2. Data` (`data`)
- **LangGraph Node ID:** `regularity`
- **Execution Scope:** Per series (`per_series = True`)
- **Runs When:** After `TargetAgent` and `CovariatesAgent` finish.

## Definition & Purpose

Checks whether each series' timestamps lie on a fixed sampling grid (including calendar frequencies such as business days, month/quarter/year starts and ends), and flags duplicate timestamps, missing grid steps, and irregular spacings.

## Main Functions

| Method | Behavior |
|---|---|
| `run_tools(state)` | Calls `analyze_regularity(state.series.index)` on each child series and sets `state.freq` to the detected pandas frequency alias (or `None` if irregular). |
| `decide(facts)` | Returns `insufficient_data` (`error`, stops series), `regular` (`ok`, or `warning` if duplicates exist), `regular_with_gaps` (`warning`), or `irregular` (`warning`, routes to `ResamplingAgent`). |
| `prompt_facts(facts)` | Trims facts to `status`, `freq`, `coverage`, `n_missing`, `n_duplicates`, `mode_delta`, `mode_delta_share`, `n_distinct_deltas`, and `largest_gap`. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.frequency.analyze_regularity` | Computes interval statistics, detects fixed/calendar grids, measures grid coverage, counts duplicates and missing timestamps, and suggests the closest natural grid for irregular data. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `regular` | `ok` / `warning` | Every timestamp sits on a fixed grid with no gaps (`warning` if duplicates exist). |
| `regular_with_gaps` | `warning` | Fixed grid detected, but some timestamps are missing. |
| `irregular` | `warning` | No fixed grid fits; `ResamplingAgent` runs in the next stage. |
| `insufficient_data` | `error` | Fewer than 3 distinct timestamps; stops processing for that series. |

## User & Chat Controls

- Controlled indirectly by time column / target / series selection on `2. Data`.
