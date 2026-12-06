
"""Shared state definitions for the Network Fault Support Assistant."""

from __future__ import annotations
from operator import add
from typing import Annotated, Any, Literal, TypedDict
from langchain_core.messages import BaseMessage


ToolName = Literal["chroma", "neo4j", "ml", "finish"]
AgentStatus = Literal[
    "running",
    "completed",
    "awaiting_input",
    "failed",
]

class ToolCall(TypedDict, total=False):
    tool: str
    arguments: dict[str, Any]
    iteration: int
    status: str
    error: str | None

class ToolResult(TypedDict, total=False):
    tool: str
    success: bool
    data: Any
    error: str | None
    iteration: int

class NetworkFaultAgentState(TypedDict, total=False):
    question: str
    messages: Annotated[list[BaseMessage], add]
    user_features: dict[str, Any] | None
    selected_tool: ToolName
    tool_arguments: dict[str, Any]
    decision_reason: str
    tool_calls: Annotated[list[ToolCall], add]
    tool_results: Annotated[list[ToolResult], add]
    sources: Annotated[list[dict[str, Any]], add]
    iteration_count: int
    max_iterations: int
    errors: Annotated[list[dict[str, Any]], add]
    final_answer: str
    status: AgentStatus

    # Input-request handling
    needs_input: bool
    requested_input: str


def create_initial_state(
    question: str,
    user_features: dict[str, Any] | None = None,
    max_iterations: int = 5,
) -> NetworkFaultAgentState:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or not 1 <= max_iterations <= 5
    ):
        raise ValueError("max_iterations must be an integer between 1 and 5.")

    if user_features is not None and not isinstance(user_features, dict):
        raise ValueError("user_features must be a dictionary or None.")

    return {
        "question": question.strip(),
        "messages": [],
        "user_features": user_features,
        "selected_tool": "finish",
        "tool_arguments": {},
        "decision_reason": "",
        "tool_calls": [],
        "tool_results": [],
        "sources": [],
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "errors": [],
        "final_answer": "",
        "status": "running",
        "needs_input": False,
        "requested_input": "",
    }
