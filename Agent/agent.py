"""Public interface for the Network Fault Support Assistant."""

from __future__ import annotations

import logging
from typing import Any

from Agent.state import create_initial_state, validate_max_iterations
from Agent.workflow import MAX_ITERATIONS, build_workflow

logger = logging.getLogger(__name__)


class NetworkFaultAgent:
    """Agentic network troubleshooting assistant (LangGraph)."""

    def __init__(self, decision_llm=None, generation_llm=None, max_iterations: int | None = None):
        self.max_iterations = validate_max_iterations(
            MAX_ITERATIONS if max_iterations is None else max_iterations
        )
        self.graph = build_workflow(decision_llm=decision_llm, generation_llm=generation_llm)

    def invoke(self, question: str, user_features: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run the agent and return the full final state.

        Args:
            question: Natural-language troubleshooting question.
            user_features: Optional real telemetry for the ML severity model.
        """
        state = create_initial_state(question, user_features, self.max_iterations)
        # Each loop is 3 nodes (decision, tool, observe) + final decision + generation.
        result = self.graph.invoke(
            state, config={"recursion_limit": 3 * self.max_iterations + 5}
        )
        logger.info("Agent finished: %s, %s tool calls", result.get("status"), result.get("iteration_count"))
        return result

    def ask(self, question: str, user_features: dict[str, Any] | None = None) -> str:
        """Return only the final answer text."""
        return self.invoke(question, user_features).get("final_answer") or (
            "The agent could not generate a response."
        )

    def get_graph(self):
        """Return the compiled graph (for visualisation / inspection)."""
        return self.graph


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = NetworkFaultAgent().invoke(
        "What are the possible causes of packet loss and how can I troubleshoot it?"
    )
    print(result["final_answer"])
    print(f"\nStatus: {result['status']} | Tool calls: {result['iteration_count']}")
    for call in result["tool_calls"]:
        print(f"- {call['iteration']}. {call['tool']} ({call['status']})")
    for source in result["sources"]:
        print(f"- source: {source}")
    for error in result["errors"]:
        print(f"- error: {error}")
