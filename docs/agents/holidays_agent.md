# Holidays Agent

- **Class:** `HolidaysAgent` (`src/fcagents/agents/holidays_agent.py`)
- **Stage / Page:** `4. Holidays` (`holidays`)
- **LangGraph Node ID:** `holidays`
- **Execution Scope:** Per series (`per_series = True`)
- **Runs When:** After `FrequencyAgent` when a fixed frequency is known and the series has numeric values.

## Definition & Purpose

Tests whether public or unofficial holidays—and the days immediately before and after them (window `0–14` days)—systematically shift the series compared to a same-weekday baseline. When effects are detected, it generates downloadable 0/1 holiday covariates and marks holiday-affected timestamps in `state.protected_index` so `OutliersAgent` never flags genuine holiday spikes as anomalies.

## Main Functions

| Method | Behavior |
|---|---|
| `applies(state)` | Skips if `state.freq` or `state.series` is missing, or if the series has timestamps only (all `NaN`). |
| `run_tools(state)` | Builds the country/subdivision calendar via `holiday_calendar()`, evaluates effects via `holiday_impact()`, writes `state.covariates` via `holiday_covariates()`, and sets `state.protected_index` via `protected_index()`. |
| `run(state, llm)` | Runs `BaseAgent.run()` and attaches the holiday profile, occurrence table, daily series, calendar, and covariates DataFrame to `result.extras`. |
| `decide(facts)` | Returns `not_applicable` (coarser than daily), `too_few_holidays`, `impact` (holidays move the series), `window_impact` (surrounding days move), or `no_impact`. |
| `prompt_facts(facts)` | Sends country/region, holiday types, window, occurrence count, `effect_day0_abs_z`, `p_day0`, top holidays, covariates, and up to 5 window effects to the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.holidays.holiday_calendar` | Fetches official and/or unofficial holiday dates for the chosen country and subdivision over the series date span. |
| `tools.holidays.holiday_impact` | Computes same-weekday baselines, robust z-scores, statistical significance (`p_day0`), per-holiday effects, and before/after window profiles. |
| `tools.holidays.holiday_covariates` | Generates binary 0/1 regressor columns (`is_holiday` plus detected holiday/window effects) aligned to the series and forecast horizon. |
| `tools.holidays.protected_index` | Maps detected holiday-affected dates back to the series index so `OutliersAgent` protects them. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `impact` | `ok` | Holidays move the series; use the suggested holiday covariates. |
| `window_impact` | `ok` | Surrounding days (before/after holidays) move; use window covariates. |
| `no_impact` | `ok` | No holiday stands out from ordinary days; holiday covariates not needed. |
| `too_few_holidays` | `ok` | Fewer than minimum occurrences fall inside the history to judge reliably. |
| `not_applicable` | `ok` | Series frequency is coarser than daily (e.g. weekly/monthly). |

## User & Chat Controls

- **UI Controls:** Country dropdown, State/region dropdown, Holiday window slider (`0–14` days), Official / Unofficial checkboxes, CSV download button.
- **Chat Commands:** `"use Germany"`, `"only California"`, `"include unofficial holidays"`, `"check 3 days around holidays"`.
