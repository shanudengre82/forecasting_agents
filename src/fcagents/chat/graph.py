"""LangGraph StateGraph for the page chat workflow with checkpointed conversation memory."""

from __future__ import annotations

import uuid
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from fcagents.chat.actions import PAGE_KEYS, Action, validate
from fcagents.chat.llm_router import route_with_llm
from fcagents.chat.parser import parse_command
from fcagents.chat.qa import llm_answer, series_stats, template_answer
from fcagents.core.checkpointer import get_checkpointer
from fcagents.guardrails.checks import check_input
from fcagents.guardrails.wrapper import wrap_llm
from fcagents.llm.backend import LLMBackend, NullBackend
from fcagents.observability import trace_span


class ChatGraphState(TypedDict):
    """JSON/msgpack-serializable LangGraph state checkpointed per ``thread_id``."""

    messages: Annotated[list[BaseMessage], add_messages]
    page: str
    user_text: str
    safe_text: str
    reply_text: str
    reply_source: str
    actions: list[dict[str, str | None]]
    stats: dict[str, Any] | None
    blocked: bool
    handled: bool
    is_question: bool


def _cfg(config: RunnableConfig) -> dict[str, Any]:
    return (config or {}).get("configurable", {})


def _node_guardrail_input(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
    verdict = check_input(state["user_text"], mode="chat_user")
    if not verdict.allowed:
        with trace_span("guardrails:chat_input", metadata={"page": state["page"], "flags": verdict.flags}) as span:
            span.update(
                output={"allowed": False, "flags": verdict.flags},
                level="WARNING",
                status_message=verdict.blocked_reason,
            )
            span.score(name="guardrail_blocked", value=1, comment=verdict.blocked_reason)
        return {
            "safe_text": verdict.text,
            "blocked": True,
            "handled": True,
            "reply_text": verdict.text,
            "reply_source": "guardrail",
            "actions": [],
            "stats": None,
            "messages": [AIMessage(content=verdict.text)],
        }
    return {
        "safe_text": verdict.text,
        "blocked": False,
        "handled": False,
        "messages": [HumanMessage(content=verdict.text)],
    }


def _node_parse_rules(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = _cfg(config).get("ctx") or {}
    page = state["page"]
    parsed = parse_command(state["safe_text"], page, ctx)
    actions = [a for a in parsed.actions if not validate(page, a, ctx)]
    errors = parsed.errors + [e for a in parsed.actions if (e := validate(page, a, ctx))]
    if actions:
        text = "Done: " + "; ".join(a.describe() for a in actions) + "." + "".join(f" {e}" for e in errors)
        return {
            "handled": True,
            "is_question": False,
            "reply_text": text,
            "reply_source": "rule",
            "actions": [{"key": a.key, "value": a.value} for a in actions],
            "stats": None,
            "messages": [AIMessage(content=text)],
        }
    if errors:
        text = " ".join(errors)
        return {
            "handled": True,
            "is_question": False,
            "reply_text": text,
            "reply_source": "rule",
            "actions": [],
            "stats": None,
            "messages": [AIMessage(content=text)],
        }
    return {"handled": False, "is_question": parsed.is_question}


def _node_route_llm(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
    c = _cfg(config)
    llm: LLMBackend = c["llm"]
    ctx = c.get("ctx") or {}
    if action := route_with_llm(state["safe_text"], state["page"], ctx, llm):
        text = f"The LLM suggests: {action.describe()}. Apply it?"
        return {
            "handled": True,
            "reply_text": text,
            "reply_source": "llm-action",
            "actions": [{"key": action.key, "value": action.value}],
            "stats": None,
            "messages": [AIMessage(content=text)],
        }
    return {"handled": False}


def _node_answer_template(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
    c = _cfg(config)
    stats = series_stats(c.get("series"), c.get("freq"))
    page_facts = c.get("page_facts") or {}
    flat = {k: v for facts in page_facts.values() for k, v in facts.items()}
    if answer := template_answer(state["safe_text"], stats, flat):
        return {
            "handled": True,
            "reply_text": answer,
            "reply_source": "rule",
            "actions": [],
            "stats": None,
            "messages": [AIMessage(content=answer)],
        }
    return {"handled": False, "stats": stats}


def _node_answer_llm(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
    c = _cfg(config)
    llm: LLMBackend = c["llm"]
    page_facts = c.get("page_facts") or {}
    stats = state.get("stats") or series_stats(c.get("series"), c.get("freq"))
    if llm.available:
        answer = llm_answer(state["safe_text"], stats, page_facts, llm)
        if answer:
            return {
                "handled": True,
                "reply_text": answer,
                "reply_source": "llm-answer",
                "actions": [],
                "stats": None,
                "messages": [AIMessage(content=answer)],
            }
        text = "The model could not produce a safe answer for that question. Here is what I know:"
        return {
            "handled": True,
            "reply_text": text,
            "reply_source": "guardrail",
            "actions": [],
            "stats": stats,
            "messages": [AIMessage(content=text)],
        }
    text = ("I can answer questions about points, missing values, frequency, mean, min/max and start/end. "
            "Turn on the language model for free-form questions. Here is what I know about the series:")
    return {
        "handled": True,
        "reply_text": text,
        "reply_source": "rule",
        "actions": [],
        "stats": stats,
        "messages": [AIMessage(content=text)],
    }


def _after_guardrail(state: ChatGraphState) -> str:
    return END if state.get("blocked") else "parse_rules"


def _after_parse(state: ChatGraphState, config: RunnableConfig) -> str:
    if state.get("handled"):
        return END
    llm: LLMBackend = _cfg(config)["llm"]
    if not state.get("is_question") and llm.available and PAGE_KEYS.get(state["page"]):
        return "route_llm"
    return "answer_template"


def _after_route_llm(state: ChatGraphState) -> str:
    return END if state.get("handled") else "answer_template"


def _after_template(state: ChatGraphState) -> str:
    return END if state.get("handled") else "answer_llm"


def build_chat_graph(checkpointer=None):
    """Compile the LangGraph ``StateGraph`` for the page chat workflow."""
    builder = StateGraph(ChatGraphState)
    builder.add_node("guardrail_input", _node_guardrail_input)
    builder.add_node("parse_rules", _node_parse_rules)
    builder.add_node("route_llm", _node_route_llm)
    builder.add_node("answer_template", _node_answer_template)
    builder.add_node("answer_llm", _node_answer_llm)

    builder.add_edge(START, "guardrail_input")
    builder.add_conditional_edges("guardrail_input", _after_guardrail, {"parse_rules": "parse_rules", END: END})
    builder.add_conditional_edges(
        "parse_rules",
        _after_parse,
        {"route_llm": "route_llm", "answer_template": "answer_template", END: END},
    )
    builder.add_conditional_edges("route_llm", _after_route_llm, {"answer_template": "answer_template", END: END})
    builder.add_conditional_edges("answer_template", _after_template, {"answer_llm": "answer_llm", END: END})
    builder.add_edge("answer_llm", END)
    return builder.compile(checkpointer=checkpointer or get_checkpointer())


def run_chat_graph(
    text: str,
    page: str,
    ctx: dict,
    series,
    freq: str | None,
    page_facts: dict[str, dict],
    llm: LLMBackend | None = None,
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Execute one chat turn through the compiled LangGraph chat workflow."""
    graph = build_chat_graph()
    tid = thread_id or f"ephemeral:{uuid.uuid4().hex}"
    wrapped_llm = wrap_llm(llm or NullBackend())
    config: RunnableConfig = {
        "configurable": {
            "thread_id": tid,
            "ctx": ctx,
            "series": series,
            "freq": freq,
            "page_facts": page_facts,
            "llm": wrapped_llm,
        }
    }
    inputs: ChatGraphState = {
        "messages": [],
        "page": page,
        "user_text": text,
        "safe_text": "",
        "reply_text": "",
        "reply_source": "rule",
        "actions": [],
        "stats": None,
        "blocked": False,
        "handled": False,
        "is_question": False,
    }
    return graph.invoke(inputs, config=config)


def get_chat_messages(thread_id: str) -> list[BaseMessage]:
    """Read checkpointed ``BaseMessage`` history for ``thread_id`` from the active LangGraph checkpointer."""
    graph = build_chat_graph()
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    return list((snapshot.values or {}).get("messages", []))
