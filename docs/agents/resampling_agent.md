# Resampling Agent

- **Class:** `ResamplingAgent` (`src/fcagents/agents/resampling_agent.py`)
- **Stage / Page:** `3. Resampling` (`resampling`)
- **LangGraph Node ID:** `resampling`
- **Execution Scope:** Per series (`per_series = True`)
- **Runs When:** When `RegularityAgent` marks a series as `irregular`, or when the user explicitly selects a target frequency (e.g. aggregating hourly data to daily).

## Definition & Purpose

Converts irregularly spaced observations (or regular series being aggregated) onto a fixed frequency grid between `1h` and `1W`, using either an auto-recommended frequency or the user's chosen frequency and aggregation function. Empty bins are left as missing timestamps for `MissingValuesAgent`.

## Main Functions

| Method | Behavior |
|---|---|
| `applies(state)` | Skips if the series is already regular and `state.resample_freq` is `"auto"` / `None`. |
| `run_tools(state)` | Evaluates all candidate frequencies via `resample_options()`, selects `recommend_freq()` or user choice, calls `resample_series()`, and replaces `state.series` and `state.freq`. |
| `run(state, llm)` | Runs `BaseAgent.run()` and stores the pre-resampling `raw_series` in `result.extras["raw_series"]` for UI overlay plotting. |
| `decide(facts)` | Returns `too_few_points` (`warning`, stops downstream stages via `_route()`), `sparse` (`warning` when empty bin share exceeds 50%), or `resampled` (`ok`). |
| `prompt_facts(facts)` | Sends chosen/recommended frequency, aggregation, bin/point counts, empty share, and finer alternatives to the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.resample.resample_options` | Evaluates every candidate frequency (`h` through `W`) for point count, total bins, empty-bin share, and minimum-points eligibility (`>= 30`). |
| `tools.resample.recommend_freq` | Picks the best balanced frequency maximizing density while keeping at least `MIN_POINTS`. |
| `tools.resample.resample_series` | Aggregates observations into the chosen frequency bins (`mean`, `sum`, `median`, `min`, `max`, `first`, `last`, `count`). |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `resampled` | `ok` | Enough data points and acceptable empty-bin share; pipeline continues. |
| `sparse` | `warning` | Enough points, but over 50% of bins are empty; coarser frequency suggested. |
| `too_few_points` | `warning` | Fewer than `30` points; pipeline stops for this series until a finer frequency is chosen. |

## User & Chat Controls

- **UI Controls:** Target frequency dropdown (`auto`, `h`..`W`), Aggregation dropdown (`mean`, `sum`, `median`, `min`, `max`, `first`, `last`, `count`).
- **Chat Commands:** `"resample to 6 hours with sum"`, `"daily, max per day"`, `"reset"`.
