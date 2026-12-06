
"""Public interface for the Network Fault Support Assistant."""

from __future__ import annotations
import logging
import os
from typing import Any
from Agent.state import create_initial_state
from Agent.workflow import build_workflow, MAX_ITERATIONS


logger = logging.getLogger(__name__)


class NetworkFaultAgent:
    """Agentic network troubleshooting assistant powered by LangGraph."""

    def __init__(
        self,
        decision_llm=None,
        generation_llm=None,
        max_iterations: int | None = None,
    ):
        """Initialize and compile the LangGraph workflow."""

        if max_iterations is None:
            max_iterations = MAX_ITERATIONS

        if (
            not isinstance(max_iterations, int)
            or isinstance(max_iterations, bool)
            or not 1 <= max_iterations <= 5
        ):
            raise ValueError(
                "max_iterations must be an integer between 1 and 5."
            )

        self.max_iterations = max_iterations

        self.graph = build_workflow(
            decision_llm=decision_llm,
            generation_llm=generation_llm,
        )

        logger.info(
            "NetworkFaultAgent initialized. Maximum tool calls: %s",
            self.max_iterations,
        )

    def invoke(
        self,
        question: str,
        user_features: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Process a user question and return the complete agent state.

        Args:
            question: Natural-language network troubleshooting question.
            user_features: Optional actual structured network measurements
                for ML fault severity prediction.

        Returns:
            Final LangGraph state, including the answer, tool history,
            retrieved evidence, sources, and errors.
        """

        initial_state = create_initial_state(
            question=question,
            user_features=user_features,
            max_iterations=self.max_iterations,
        )

        logger.info("Processing question: %s", question)

        try:
            result = self.graph.invoke(
                initial_state,
                config={
                    "recursion_limit": 50,
                },
            )

            logger.info(
                "Agent finished. Status: %s | Tool calls: %s",
                result.get("status"),
                result.get("iteration_count", 0),
            )

            if result.get("needs_input"):
                logger.info(
                "Agent is waiting for user input: %s",
                result.get("requested_input"),
            )

            return result

        except Exception:
            logger.exception("Agent execution failed.")
            raise

    def ask(
        self,
        question: str,
        user_features: dict[str, Any] | None = None,
    ) -> str:
        """Convenience method that returns only the final answer."""

        result = self.invoke(
            question=question,
            user_features=user_features,
        )

        return result.get(
            "final_answer",
            "The agent could not generate a response.",
        )

    def get_graph(self):
        """Return the compiled graph for visualization and inspection."""

        return self.graph


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    agent = NetworkFaultAgent()

    response = agent.invoke(
        "What are the possible causes of packet loss "
        "and how can I troubleshoot it?"
    )

    print("\n" + "=" * 70)
    print("NETWORK FAULT SUPPORT ASSISTANT")
    print("=" * 70)

    print("\nFINAL ANSWER:\n")
    print(response["final_answer"])

    print("\nEXECUTION SUMMARY:")
    print(f"Status: {response['status']}")
    print(f"Tool calls: {response['iteration_count']}")
    if response.get("needs_input"):
        print("\nREQUESTED INPUT:")
        print(response.get("requested_input"))

    print("\nTOOLS USED:")
    for call in response["tool_calls"]:
        print(
            f"- {call['tool']} | "
            f"{call['status']} | "
            f"Iteration {call['iteration']}"
        )

    print("\nSOURCES:")
    for source in response["sources"]:
        print(f"- {source}")

    if response["errors"]:
        print("\nERRORS:")
        for error in response["errors"]:
            print(error)
