
"""Integration tests for the Network Fault Support Assistant.

These tests use:
- Real ChromaDB retrieval
- Real Neo4j graph queries
- The real trained ML model
- Fake LLMs for predictable workflow decisions and final responses

Run from the project root:
    python -m pytest Agent/test_agent.py -v -s
"""

from __future__ import annotations

from collections import deque
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from Agent.agent import NetworkFaultAgent
from Agent.state import create_initial_state
from Agent.tools import execute_tool


# ============================================================
# REAL SAMPLE TELEMETRY
# ============================================================

# This is based on an actual row from:
# data/processed/processed_test.csv
#
# These are input features, not the target severity label.

SAMPLE_FEATURES: dict[str, Any] = {
    "location": "location 481",
    "event__event_type_34__count": 1,
    "event__event_type_35__count": 1,
    "event__record_count": 2,
    "log__feature_228__count": 1,
    "log__feature_230__count": 1,
    "log__feature_308__count": 1,
    "log__feature_310__count": 1,
    "log__record_count": 4,
    "log__volume_sum": 98,
    "resource__record_count": 1,
    "resource__resource_type_2__count": 1,
    "severity_type__record_count": 1,
    "severity_type__severity_type_2__count": 1,
}


# ============================================================
# FAKE LLMs
# ============================================================

class FakeDecisionLLM:
    """Return predefined tool decisions instead of calling Ollama."""

    def __init__(self, decisions: list[dict[str, Any]]):
        self.decisions = deque(decisions)

    def with_structured_output(self, schema):
        """Match the interface used by the workflow."""
        return self

    def invoke(self, messages):
        """Return the next predefined structured decision."""
        from Agent.workflow import ToolDecision

        if not self.decisions:
            return ToolDecision(
                tool="finish",
                reason="No more test decisions.",
            )

        decision_data = self.decisions.popleft()
        return ToolDecision(**decision_data)


class FakeGenerationLLM:
    """Return a predictable final answer without calling Ollama."""

    def invoke(self, messages):
        return AIMessage(
            content=(
                "Test response: the agent completed its investigation "
                "using the available tool results."
            )
        )


# ============================================================
# HELPERS
# ============================================================

def make_agent(
    decisions: list[dict[str, Any]],
    max_iterations: int = 5,
) -> NetworkFaultAgent:
    """Create an agent with fake LLMs and real tools."""

    return NetworkFaultAgent(
        decision_llm=FakeDecisionLLM(decisions),
        generation_llm=FakeGenerationLLM(),
        max_iterations=max_iterations,
    )


def find_tool_result(
    response: dict[str, Any],
    tool_name: str,
) -> dict[str, Any]:
    """Find a tool's result in the final agent state."""

    for result in response.get("tool_results", []):
        if result.get("tool") == tool_name:
            return result

    raise AssertionError(
        f"No result found for tool: {tool_name}"
    )


# ============================================================
# 1. STATE TESTS
# ============================================================

def test_initial_state_is_valid():
    """The initial state should contain all required fields."""

    state = create_initial_state(
        question="Why is my network experiencing packet loss?"
    )

    assert state["question"] == (
        "Why is my network experiencing packet loss?"
    )
    assert state["status"] == "running"
    assert state["iteration_count"] == 0
    assert state["max_iterations"] == 5
    assert state["tool_calls"] == []
    assert state["tool_results"] == []
    assert state["sources"] == []
    assert state["errors"] == []
    assert state["needs_input"] is False
    assert state["requested_input"] == ""


def test_initial_state_accepts_telemetry():
    """Structured telemetry should be stored in the state."""

    state = create_initial_state(
        question="Predict the network fault severity.",
        user_features=SAMPLE_FEATURES,
    )

    assert state["user_features"] == SAMPLE_FEATURES


def test_initial_state_rejects_empty_question():
    """An empty question should raise ValueError."""

    with pytest.raises(ValueError):
        create_initial_state(question="   ")


def test_initial_state_rejects_invalid_max_iterations():
    """The maximum iteration count must be between 1 and 5."""

    with pytest.raises(ValueError):
        create_initial_state(
            question="Test question",
            max_iterations=10,
        )


# ============================================================
# 2. REAL CHROMADB TOOL TEST
# ============================================================

def test_real_chroma_tool():
    """Execute an actual semantic search against ChromaDB."""

    result = execute_tool(
        tool_name="chroma",
        arguments={
            "query": "What causes packet loss in a network?",
            "top_k": 3,
        },
    )

    print("\nCHROMA RESULT:")
    print(result)

    assert result["tool"] == "chroma"
    assert result["success"] is True
    assert result["data"] is not None

    documents = result["data"].get("documents", [])

    assert isinstance(documents, list)
    assert result["data"]["result_count"] == len(documents)

    if documents:
        assert any(
            document.get("content") or document.get("text")
            for document in documents
        )


# ============================================================
# 3. REAL NEO4J TOOL TEST
# ============================================================

def test_real_neo4j_tool():
    """Execute an actual query against the Neo4j knowledge graph."""

    result = execute_tool(
        tool_name="neo4j",
        arguments={
            "question": "What devices and causes are related to packet loss?",
            "limit": 10,
        },
    )

    print("\nNEO4J RESULT:")
    print(result)

    if not result["success"]:
        pytest.skip(
            "Neo4j integration is unavailable: "
            f"{result.get('error')}"
        )

    assert result["tool"] == "neo4j"
    assert result["success"] is True
    assert isinstance(result["data"], dict)


# ============================================================
# 4. REAL ML TOOL TEST
# ============================================================

def test_real_ml_prediction_tool():
    """Run the actual trained ML model using real sample features."""

    result = execute_tool(
        tool_name="ml",
        arguments={
            "features": SAMPLE_FEATURES,
        },
        user_features=SAMPLE_FEATURES,
    )

    print("\nML PREDICTION RESULT:")
    print(result)

    assert result["tool"] == "ml"
    assert result["success"] is True

    prediction = result["data"]

    assert prediction is not None
    assert prediction["predicted_severity"] in (0, 1, 2)
    assert "severity_description" in prediction
    assert "probabilities" in prediction
    assert "model_used" in prediction


# ============================================================
# 5. TOOL VALIDATION TESTS
# ============================================================

def test_unknown_tool_returns_failure():
    """An unknown tool should return a failure instead of crashing."""

    result = execute_tool(
        tool_name="unknown_tool",
        arguments={},
    )

    assert result["success"] is False
    assert result["data"] is None
    assert "Unknown tool" in result["error"]


def test_invalid_chroma_arguments_return_failure():
    """Invalid ChromaDB arguments should be handled safely."""

    result = execute_tool(
        tool_name="chroma",
        arguments={
            "query": "",
            "top_k": 3,
        },
    )

    assert result["success"] is False
    assert result["error"] is not None


def test_ml_without_features_returns_failure():
    """The ML tool must not predict without actual telemetry."""

    result = execute_tool(
        tool_name="ml",
        arguments={},
        user_features=None,
    )

    assert result["success"] is False
    assert result["error"] is not None


# ============================================================
# 6. AGENT WORKFLOW TESTS
# ============================================================

def test_agent_runs_chroma_and_finishes():
    """The agent should execute ChromaDB and generate a final answer."""

    agent = make_agent([
        {
            "tool": "chroma",
            "reason": "Technical documentation is needed.",
            "query": "What causes packet loss?",
            "top_k": 3,
        },
        {
            "tool": "finish",
            "reason": "The retrieved documentation is sufficient.",
        },
    ])

    response = agent.invoke(
        question="What causes packet loss?"
    )

    print("\nAGENT RESPONSE:")
    print(response["final_answer"])

    assert response["status"] == "completed"
    assert response["iteration_count"] == 1
    assert response["tool_calls"][0]["tool"] == "chroma"
    assert response["tool_calls"][0]["status"] == "success"
    assert response["final_answer"]


def test_agent_executes_all_three_real_tools():
    """The workflow should execute Chroma, Neo4j, and ML."""

    agent = make_agent([
        {
            "tool": "chroma",
            "reason": "Retrieve technical documentation.",
            "query": "Network packet loss troubleshooting",
            "top_k": 3,
        },
        {
            "tool": "neo4j",
            "reason": "Investigate related network faults and devices.",
            "query": "What devices and causes are related to packet loss?",
            "limit": 10,
        },
        {
            "tool": "ml",
            "reason": "Predict severity using the supplied telemetry.",
        },
    ], max_iterations=3)

    response = agent.invoke(
        question=(
            "Investigate this network issue, retrieve relevant "
            "documentation, examine related causes, and predict "
            "the fault severity."
        ),
        user_features=SAMPLE_FEATURES,
    )

    print("\nFULL WORKFLOW RESPONSE:")
    print(response["final_answer"])

    print("\nTOOLS EXECUTED:")
    for call in response["tool_calls"]:
        print(call)

    assert response["status"] == "completed"
    assert response["iteration_count"] == 3

    executed_tools = [
        call["tool"]
        for call in response["tool_calls"]
    ]

    assert executed_tools == ["chroma", "neo4j", "ml"]

    # ChromaDB and ML must successfully execute.
    assert find_tool_result(response, "chroma")["success"] is True
    assert find_tool_result(response, "ml")["success"] is True

    # Neo4j is expected to be connected and populated for this
    # integration test. A failed result should be investigated.
    assert find_tool_result(response, "neo4j")["success"] is True

    assert response["final_answer"]


def test_agent_requests_missing_telemetry():
    """The agent should request features instead of inventing a prediction."""

    agent = make_agent([
        {
            "tool": "request_input",
            "reason": "The user requested severity prediction without telemetry.",
        },
    ])

    response = agent.invoke(
        question="Predict the severity of my network fault."
    )

    print("\nREQUESTED INPUT:")
    print(response["requested_input"])

    assert response["status"] == "awaiting_input"
    assert response["needs_input"] is True
    assert response["requested_input"]
    assert response["iteration_count"] == 0
    assert response["tool_calls"] == []


def test_agent_does_not_request_telemetry_for_general_troubleshooting():
    """General troubleshooting should not trigger an ML input request."""

    agent = make_agent([
        {
            "tool": "chroma",
            "reason": "Documentation can help answer the question.",
            "query": "How can I troubleshoot packet loss?",
            "top_k": 3,
        },
        {
            "tool": "finish",
            "reason": "The investigation is complete.",
        },
    ])

    response = agent.invoke(
        question="How can I troubleshoot packet loss?"
    )

    assert response["status"] == "completed"
    assert response["needs_input"] is False
    assert response["iteration_count"] == 1


def test_agent_respects_maximum_tool_calls():
    """The workflow must not exceed its configured tool-call limit."""

    agent = make_agent([
        {
            "tool": "chroma",
            "reason": "Search documentation.",
            "query": "Packet loss",
            "top_k": 3,
        },
        {
            "tool": "neo4j",
            "reason": "Search graph relationships.",
            "query": "Packet loss causes",
            "limit": 10,
        },
    ], max_iterations=1)

    response = agent.invoke(
        question="Investigate packet loss."
    )

    assert response["iteration_count"] == 1
    assert len(response["tool_calls"]) == 1
    assert response["tool_calls"][0]["tool"] == "chroma"
    assert response["status"] == "completed"


def test_agent_uses_real_ml_when_features_are_available():
    """The workflow should execute ML when telemetry is supplied."""

    agent = make_agent([
        {
            "tool": "ml",
            "reason": "The user supplied structured telemetry.",
        },
    ], max_iterations=1)

    response = agent.invoke(
        question="Predict the severity of this network fault.",
        user_features=SAMPLE_FEATURES,
    )

    ml_result = find_tool_result(response, "ml")

    assert response["status"] == "completed"
    assert response["iteration_count"] == 1
    assert ml_result["success"] is True
    assert ml_result["data"]["predicted_severity"] in (0, 1, 2)


# ============================================================
# 7. PUBLIC AGENT INTERFACE TESTS
# ============================================================

def test_agent_ask_returns_string():
    """The ask() convenience method should return only the answer."""

    agent = make_agent([
        {
            "tool": "chroma",
            "reason": "Retrieve documentation.",
            "query": "Packet loss",
            "top_k": 3,
        },
        {
            "tool": "finish",
            "reason": "Enough information was retrieved.",
        },
    ])

    answer = agent.ask(
        "What is packet loss?"
    )

    assert isinstance(answer, str)
    assert answer.strip()


def test_agent_exposes_compiled_graph():
    """The public interface should expose its compiled graph."""

    agent = make_agent([
        {
            "tool": "finish",
            "reason": "No tool execution is required.",
        },
    ])

    graph = agent.get_graph()

    assert graph is not None
    assert hasattr(graph, "nodes")


# ============================================================
# RUN DIRECTLY WITH PYTHON
# ============================================================

if __name__ == "__main__":
    raise SystemExit(
        pytest.main([__file__, "-v", "-s"])
    )
