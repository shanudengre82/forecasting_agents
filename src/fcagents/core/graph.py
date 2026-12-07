"""LangGraph StateGraph builders for per-stage and full-pipeline execution."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from fcagents.core.agent import AgentResult, BaseAgent, skipped
from fcagents.core.multi import run_per_series
from fcagents.core.state import PipelineState
from fcagents.llm.backend import LLMBackend


class StageGraphState(TypedDict):
    """LangGraph state for executing one pipeline stage (or the full pipeline)."""

    pipeline_state: Any  # PipelineState (mutated/forked per stage)
    llm: Any  # LLMBackend (wrapped in GuardedLLMBackend)
    results: Annotated[list[AgentResult], operator.add]


def _make_agent_node(agent: BaseAgent, route_fn: Callable[[BaseAgent, AgentResult], str | None]):
    def _node(graph_state: StageGraphState) -> dict[str, Any]:
        state: PipelineState = graph_state["pipeline_state"]
        llm: LLMBackend = graph_state["llm"]
        if state.stopped:
            result = skipped(agent, state.stopped)
        elif agent.per_series:
            result = run_per_series(agent, state, llm, route_fn)
        elif skip_reason := agent.applies(state):
            result = skipped(agent, skip_reason)
        else:
            result = agent.run(state, llm)
            state.stopped = route_fn(agent, result)
        return {"pipeline_state": state, "results": [result]}

    _node.__name__ = f"node_{agent.name}"
    return _node


def build_stage_graph(
    agents: list[BaseAgent],
    route_fn: Callable[[BaseAgent, AgentResult], str | None],
):
    """Compile a LangGraph ``StateGraph`` whose nodes are the agents of a single pipeline stage."""
    builder = StateGraph(StageGraphState)
    prev = START
    for agent in agents:
        builder.add_node(agent.name, _make_agent_node(agent, route_fn))
        builder.add_edge(prev, agent.name)
        prev = agent.name
    builder.add_edge(prev, END)
    return builder.compile()


def build_pipeline_graph(
    stages: dict[str, list[BaseAgent]],
    route_fn: Callable[[BaseAgent, AgentResult], str | None],
):
    """Compile a single end-to-end LangGraph ``StateGraph`` spanning every agent across all stages."""
    all_agents = [agent for agents in stages.values() for agent in agents]
    return build_stage_graph(all_agents, route_fn)


def stream_stage(
    graph,
    state: PipelineState,
    llm: LLMBackend,
) -> Iterator[tuple[AgentResult, PipelineState]]:
    """Stream ``(AgentResult, PipelineState)`` pairs as each LangGraph agent node finishes."""
    initial: StageGraphState = {"pipeline_state": state, "llm": llm, "results": []}
    for update in graph.stream(initial, stream_mode="updates"):
        for node_payload in update.values():
            new_state = node_payload["pipeline_state"]
            for result in node_payload["results"]:
                yield result, new_state
