"""Public interface for the Network Fault Support Assistant."""

from __future__ import annotations

import logging
from typing import Any

from Agent.state import create_initial_state, validate_max_iterations
from Agent.workflow import MAX_ITERATIONS, build_workflow

logger = logging.getLogger(__name__)


def _failed_state(question: Any, message: str, stage: str, exc: Exception) -> dict[str, Any]:
    """A complete, well-formed state describing a run that could not happen."""
    return {
        "question": question if isinstance(question, str) else "",
        "user_features": None,
        "selected_tool": "finish",
        "tool_arguments": {},
        "decision_reason": "",
        "tool_calls": [],
        "tool_results": [],
        "observations": [],
        "sources": [],
        "errors": [{"stage": stage, "error": f"{type(exc).__name__}: {exc}"}],
        "iteration_count": 0,
        "max_iterations": 0,
        "final_answer": message,
        "status": "failed",
        "needs_input": False,
        "requested_input": "",
        "limit_reached": False,
    }


class NetworkFaultAgent:
    """Agentic network troubleshooting assistant (LangGraph)."""

    def __init__(self, decision_llm=None, generation_llm=None, max_iterations: int | None = None):
        self.max_iterations = validate_max_iterations(
            MAX_ITERATIONS if max_iterations is None else max_iterations
        )
        self.graph = build_workflow(decision_llm=decision_llm, generation_llm=generation_llm)

    def invoke(self, question: str, user_features: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run the agent and return the full final state. Never raises for bad input.

        Invalid input (empty question, wrong types) or an unexpected internal error
        returns a state with status "failed", an explanation in ``final_answer`` and
        the problem in ``errors``.

        Args:
            question: Natural-language troubleshooting question.
            user_features: Optional real telemetry for the ML severity model.
        """
        try:
            state = create_initial_state(question, user_features, self.max_iterations)
        except ValueError as exc:
            logger.warning("Invalid input: %s", exc)
            return _failed_state(question, f"Invalid input: {exc}", "input", exc)

        try:
            # Each loop is 3 nodes (decision, tool, observe) + final decision + generation.
            result = self.graph.invoke(
                state, config={"recursion_limit": 3 * self.max_iterations + 5}
            )
        except Exception as exc:  # last line of defence: never crash the caller
            logger.exception("Agent run failed")
            return _failed_state(
                question, f"The agent hit an unexpected error: {type(exc).__name__}: {exc}", "agent", exc
            )

        logger.info("Agent finished: %s, %s tool calls", result.get("status"), result.get("iteration_count"))
        logger.info("Final agent response:\n%s",result.get("final_answer", ""),)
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
    import json
    import os

    os.makedirs("test_logs", exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                "test_logs/agent_run.log",
                encoding="utf-8",
            ),
        ],
    )

    agent = NetworkFaultAgent()

    print("\n=== Network Fault Support Assistant ===")

    question = input("\nEnter your network question: ").strip()

    if not question:
        print("Question cannot be empty.")
        raise SystemExit(1)

    features = None

    raw_features = input(
        "\nEnter real network telemetry as JSON "
        "(or press Enter to skip): "
    ).strip()

    if raw_features:
        try:
            features = json.loads(raw_features)

            if not isinstance(features, dict) or not features:
                raise ValueError("Telemetry must be a non-empty JSON object.")

        except (json.JSONDecodeError, ValueError) as exc:
            print(f"Invalid telemetry: {exc}")
            raise SystemExit(1)

    result = agent.invoke(
        question=question,
        user_features=features,
    )

    # If ML was requested but telemetry was missing,
    # collect it and run the agent again.
    if result.get("needs_input"):
        print("\n" + result["final_answer"])

        raw_features = input(
            "\nEnter your actual network telemetry as JSON: "
        ).strip()

        try:
            features = json.loads(raw_features)

            if not isinstance(features, dict) or not features:
                raise ValueError("Telemetry must be a non-empty JSON object.")

        except (json.JSONDecodeError, ValueError) as exc:
            print(f"Invalid telemetry: {exc}")
            raise SystemExit(1)

        result = agent.invoke(
            question=question,
            user_features=features,
        )

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(result["final_answer"])

    print(f"\nStatus: {result['status']}")
    print(f"Tool calls: {result['iteration_count']}")

    for call in result["tool_calls"]:
        print(
            f"- {call['iteration']}. "
            f"{call['tool']} ({call['status']})"
        )

    for error in result["errors"]:
        print(f"- Error: {error}")
