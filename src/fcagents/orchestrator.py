"""Runs agents in stages (one per app page) with rule-based routing, yielding results so the UI can stream them."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from fcagents.agents.covariates_agent import CovariatesAgent
from fcagents.agents.exploration_agent import DataExplorationAgent
from fcagents.agents.frequency_agent import FrequencyAgent
from fcagents.agents.holidays_agent import HolidaysAgent
from fcagents.agents.missing_values_agent import MissingValuesAgent
from fcagents.agents.outliers_agent import OutliersAgent
from fcagents.agents.regularity_agent import RegularityAgent
from fcagents.agents.resampling_agent import ResamplingAgent
from fcagents.agents.target_agent import TargetAgent
from fcagents.agents.time_index_agent import TimeIndexAgent
from fcagents.core.agent import AgentResult, BaseAgent
from fcagents.core.graph import build_pipeline_graph, build_stage_graph, stream_stage
from fcagents.core.state import PipelineState
from fcagents.guardrails.wrapper import wrap_llm
from fcagents.llm.backend import LLMBackend, NullBackend
from fcagents.observability import trace_span

STAGES: dict[str, list[BaseAgent]] = {
    "explore": [DataExplorationAgent()],
    "data": [TimeIndexAgent(), TargetAgent(), CovariatesAgent(), RegularityAgent()],
    "resampling": [ResamplingAgent(), FrequencyAgent()],
    "holidays": [HolidaysAgent()],
    "outliers": [OutliersAgent()],
    "missing": [MissingValuesAgent()],
}
STAGE_TITLES = {"explore": "Explore", "data": "Data", "resampling": "Resampling", "holidays": "Holidays",
                "outliers": "Outliers", "missing": "Missing values"}
PIPELINE: list[BaseAgent] = [a for agents in STAGES.values() for a in agents]


def _route(agent: BaseAgent, result: AgentResult) -> str | None:
    """Return a reason to stop the pipeline after ``result``, or None to continue."""
    if result.status == "error":
        return f"Stopped: {agent.title} could not proceed."
    if agent.name == "resampling" and result.decision == "too_few_points":
        return "Skipped: too few data points after resampling; choose a finer frequency first."
    return None


def initial_state(df: pd.DataFrame, time_col: str | None = None, targets: tuple[str, ...] = (),
                  series_ids: tuple | None = None) -> PipelineState:
    return PipelineState(raw=df, time_col=time_col, targets=tuple(targets), series_ids=series_ids)


_STAGE_GRAPHS: dict[str, object] = {}
_PIPELINE_GRAPH = None


def get_stage_graph(stage: str):
    """Return the compiled LangGraph ``StateGraph`` for ``stage``."""
    if stage not in _STAGE_GRAPHS:
        _STAGE_GRAPHS[stage] = build_stage_graph(STAGES[stage], _route)
    return _STAGE_GRAPHS[stage]


def get_pipeline_graph():
    """Return the compiled end-to-end LangGraph ``StateGraph`` covering all stages."""
    global _PIPELINE_GRAPH
    if _PIPELINE_GRAPH is None:
        _PIPELINE_GRAPH = build_pipeline_graph(STAGES, _route)
    return _PIPELINE_GRAPH


def run_stage(stage: str, state: PipelineState, llm: LLMBackend | None = None,
              session_id: str | None = None, **prefs) -> Iterator[tuple[AgentResult, PipelineState]]:
    """Run one stage on a fork of ``state`` via its compiled LangGraph ``StateGraph``."""
    llm = wrap_llm(llm or NullBackend())
    state = state.fork(**prefs)
    graph = get_stage_graph(stage)
    with trace_span(
        f"stage:{stage}",
        metadata={"stage": stage, "llm": llm.name, "n_rows": len(state.raw)},
        session_id=session_id,
        tags=["pipeline", f"stage:{stage}"],
    ) as span:
        statuses: dict[str, str] = {}
        for result, new_state in stream_stage(graph, state, llm):
            state = new_state
            statuses[result.agent] = result.status
            yield result, state
        span.update(output={"statuses": statuses, "stopped": bool(state.stopped)})


def run_pipeline(
    df: pd.DataFrame,
    llm: LLMBackend | None = None,
    time_col: str | None = None,
    target_col: str | None = None,
    series_id: str | None = None,
    targets: tuple[str, ...] = (),
    series_ids: tuple | None = None,
    resample_freq: str = "auto",
    resample_agg: str = "mean",
    fill_method: str = "auto",
    **more_prefs,
) -> Iterator[tuple[AgentResult, PipelineState]]:
    """All stages in one go (tests, scripts and the container smoke test). ``target_col`` / ``series_id`` pick
    one series. ``more_prefs``: covariate_overrides, holiday_country,
    holiday_subdiv, holiday_types, holiday_window, outlier_threshold, outlier_actions."""
    targets = tuple(targets) or ((target_col,) if target_col else ())
    series_ids = series_ids or ((series_id,) if series_id is not None else None)
    state = initial_state(df, time_col, targets, series_ids)
    prefs = {"resample_freq": resample_freq, "resample_agg": resample_agg, "fill_method": fill_method,
             **more_prefs}
    for stage in STAGES:
        for result, state in run_stage(stage, state, llm, **prefs):
            yield result, state
