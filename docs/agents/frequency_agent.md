# Frequency Agent

- **Class:** `FrequencyAgent` (`src/fcagents/agents/frequency_agent.py`)
- **Stage / Page:** `3. Resampling` (`resampling`)
- **LangGraph Node ID:** `frequency`
- **Execution Scope:** Per series (`per_series = True`)
- **Runs When:** Whenever a fixed frequency is known (either detected by `RegularityAgent` or produced by `ResamplingAgent`).

## Definition & Purpose

Names the series' fixed sampling frequency in plain language and as a pandas alias (e.g. `h` / hourly, `D` / daily, `B` / business day, `W-SUN` / weekly), quantifies expected vs. observed points and longest gap runs, and proposes candidate seasonal periods for downstream agents (`OutliersAgent`, `MissingValuesAgent`).

## Main Functions

| Method | Behavior |
|---|---|
| `run_tools(state)` | Calls `describe_frequency(state.series.index, state.freq)` to compute coverage, gap runs, and candidate seasonal periods. |
| `run(state, llm)` | Runs `BaseAgent.run()` and attaches `result.extras["missing_index"]` (the exact `DatetimeIndex` of missing timestamps) for chart overlays. |
| `decide(facts)` | Uses the detected pandas frequency alias as the decision key (`ok` if complete, `warning` if timestamps are missing). |
| `prompt_facts(facts)` | Sends alias, label, seasonal periods, expected/observed/missing counts, coverage, and top 2 longest gaps to the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.frequency.describe_frequency` | Translates pandas frequency alias to human label, enumerates missing timestamps and contiguous gap runs, and maps the frequency to candidate seasonal periods (e.g. hourly → `[24, 168]`). |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `<alias>` | `ok` / `warning` | The pandas frequency alias (e.g. `h`, `D`, `B`, `W-SUN`, `MS`). Status is `warning` when missing timestamps exist. |

## User & Chat Controls

- Controlled via the Resampling frequency selector on `3. Resampling` (or chat commands such as `"what is the frequency?"`).
