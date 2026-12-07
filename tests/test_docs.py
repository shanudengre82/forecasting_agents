"""Documentation integrity tests: every agent, its tools, and the workflow/memory guide stay documented."""

from pathlib import Path

import pytest

from fcagents.orchestrator import PIPELINE

ROOT = Path(__file__).resolve().parents[1]
AGENTS_DOCS = ROOT / "docs" / "agents"
WORKFLOW_DOC = ROOT / "docs" / "workflow_langchain_langgraph.md"


@pytest.mark.parametrize("agent", PIPELINE, ids=lambda a: a.name)
def test_every_agent_has_dedicated_doc_with_all_tools(agent):
    doc = AGENTS_DOCS / f"{agent.name}_agent.md"
    assert doc.is_file(), f"Missing agent documentation: {doc}"
    text = doc.read_text()
    assert agent.title in text
    for tool in agent.tools:
        assert tool in text, f"{doc.name} is missing tool reference '{tool}'"

    index = (AGENTS_DOCS / "README.md").read_text()
    assert doc.name in index, f"{doc.name} is not linked from docs/agents/README.md"


def test_workflow_and_memory_doc_exists_and_is_linked_from_readme():
    assert WORKFLOW_DOC.is_file()
    workflow = WORKFLOW_DOC.read_text()
    for term in ("LangChain", "LangGraph", "FcAgentsChatModel", "StateGraph", "MemorySaver", "SqliteSaver",
                 "Short-Term", "Long-Term"):
        assert term in workflow, f"Workflow doc missing '{term}'"

    readme = (ROOT / "README.md").read_text()
    assert "docs/agents/README.md" in readme
    assert "docs/workflow_langchain_langgraph.md" in readme
