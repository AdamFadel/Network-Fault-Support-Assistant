"""Shared state for the Network Fault Support Assistant agent."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict

AgentStatus = Literal["running", "completed", "awaiting_input", "failed"]

MAX_ALLOWED_ITERATIONS = 5


class NetworkFaultAgentState(TypedDict, total=False):
    # Input
    question: str
    user_features: dict[str, Any] | None

    # Decision LLM output (current step)
    selected_tool: str
    tool_arguments: dict[str, Any]
    decision_reason: str

    # History (lists are appended to, never overwritten)
    tool_calls: Annotated[list[dict[str, Any]], add]
    tool_results: Annotated[list[dict[str, Any]], add]
    observations: Annotated[list[str], add]  # short text the Decision LLM reads
    sources: Annotated[list[dict[str, Any]], add]
    errors: Annotated[list[dict[str, Any]], add]

    # Loop control
    iteration_count: int
    max_iterations: int

    # Output
    final_answer: str
    status: AgentStatus
    needs_input: bool
    requested_input: str
    limit_reached: bool  # True when the loop stopped because of the call limit


def validate_max_iterations(value: Any) -> int:
    """Return value if it is an int in 1..5, otherwise raise ValueError."""
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= MAX_ALLOWED_ITERATIONS
    ):
        raise ValueError(
            f"max_iterations must be an integer between 1 and {MAX_ALLOWED_ITERATIONS}."
        )
    return value


def create_initial_state(
    question: str,
    user_features: dict[str, Any] | None = None,
    max_iterations: int = MAX_ALLOWED_ITERATIONS,
) -> NetworkFaultAgentState:
    """Build a validated starting state for one user request."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if user_features is not None and not isinstance(user_features, dict):
        raise ValueError("user_features must be a dictionary or None.")

    return {
        "question": question.strip(),
        "user_features": user_features,
        "selected_tool": "finish",
        "tool_arguments": {},
        "decision_reason": "",
        "tool_calls": [],
        "tool_results": [],
        "observations": [],
        "sources": [],
        "errors": [],
        "iteration_count": 0,
        "max_iterations": validate_max_iterations(max_iterations),
        "final_answer": "",
        "status": "running",
        "needs_input": False,
        "requested_input": "",
        "limit_reached": False,
    }
