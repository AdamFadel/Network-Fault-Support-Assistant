
"""LangGraph workflow for the Network Fault Support Assistant."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START, END

from Agent.state import NetworkFaultAgentState
from Agent.tools import execute_tool


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")

MAX_ITERATIONS = min(
    max(int(os.getenv("MAX_ITERATIONS", "5")), 1),
    5,
)

AVAILABLE_TOOL_NAMES = ("chroma", "neo4j", "ml")


# =========================================================
# STRUCTURED DECISION OUTPUT
# =========================================================

class ToolDecision(BaseModel):
    """Structured decision returned by the Decision LLM."""

    tool: Literal[
    "chroma",
    "neo4j",
    "ml",
    "request_input",
    "finish",
    ] = Field(
    description=(
        "Select a tool, request missing user input, "
        "or finish."
        )
    )

    reason: str = Field(
        description="Why this tool is needed or why the agent can finish."
    )

    query: str | None = Field(
        default=None,
        description="Search query for ChromaDB or question for Neo4j."
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of ChromaDB documents to retrieve."
    )

    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of Neo4j graph nodes."
    )


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def _serialize(value: Any) -> str:
    """Convert objects into JSON-safe strings."""

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
        indent=2,
    )


def _source_key(source: dict[str, Any]) -> tuple:
    """Create a stable key for identifying duplicate sources."""

    return (
        source.get("type"),
        source.get("source"),
        source.get("source_id"),
        source.get("url"),
        source.get("chunk_index"),
    )


def _extract_sources(
    tool_name: str,
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract source information from successful tool results."""

    sources: list[dict[str, Any]] = []

    if tool_name == "chroma":
        for document in data.get("documents", []):
            source = document.get("source")

            if source:
                sources.append({
                    "type": "document",
                    "source": source,
                    "topic": document.get("topic"),
                    "chunk_index": document.get("chunk_index"),
                })

    elif tool_name == "neo4j":
        for graph_source in data.get("sources", []):
            properties = graph_source.get("properties", {})

            sources.append({
                "type": "graph_source",
                "source_id": properties.get("source_id"),
                "title": properties.get("title"),
                "url": properties.get("url"),
                "publisher": properties.get("publisher"),
                "topic": properties.get("topic"),
            })

    return sources


def _get_attempted_tools(
    tool_results: list[dict[str, Any]],
) -> set[str]:
    """Return the names of tools already executed in this request."""

    return {
        result.get("tool")
        for result in tool_results
        if result.get("tool") in AVAILABLE_TOOL_NAMES
    }


def _get_available_tools(
    user_features: dict[str, Any] | None,
    tool_results: list[dict[str, Any]],
) -> list[str]:
    """Return tools that have not already been executed."""

    attempted = _get_attempted_tools(tool_results)

    available = [
        tool_name
        for tool_name in ("chroma", "neo4j")
        if tool_name not in attempted
    ]

    # ML requires actual structured telemetry.
    if user_features and "ml" not in attempted:
        available.append("ml")

    return available


def _fallback_tool(
    question: str,
    available_tools: list[str],
) -> str:
    """
    Select another available tool when the Decision LLM
    unnecessarily selects a tool that has already run.
    """

    if not available_tools:
        return "finish"

    question_lower = question.lower()

    # Prefer documentation for explanations and troubleshooting.
    documentation_keywords = (
        "troubleshoot",
        "troubleshooting",
        "how to fix",
        "how can i fix",
        "how do i fix",
        "steps",
        "manual",
        "documentation",
        "explain",
        "what causes",
    )

    # Prefer graph investigation for relationships and components.
    graph_keywords = (
        "relationship",
        "relationships",
        "connected",
        "connection between",
        "related devices",
        "components",
        "knowledge graph",
        "possible causes",
        "causes of",
    )

    if (
        "neo4j" in available_tools
        and any(word in question_lower for word in graph_keywords)
    ):
        return "neo4j"

    if (
        "chroma" in available_tools
        and any(word in question_lower for word in documentation_keywords)
    ):
        return "chroma"

    # Use the first remaining available tool as a safe fallback.
    return available_tools[0]
# =========================================================
# BUILD WORKFLOW
# =========================================================

def build_workflow(
    decision_llm=None,
    generation_llm=None,
):
    """Build and compile the complete LangGraph workflow."""

    if LLM_PROVIDER != "ollama" and decision_llm is None:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}. "
            "This implementation currently supports Ollama."
        )

    if decision_llm is None:
        decision_llm = ChatOllama(
            model=LLM_MODEL,
            temperature=0,
        )

    if generation_llm is None:
        generation_llm = decision_llm

    decision_chain = decision_llm.with_structured_output(ToolDecision)

    # -----------------------------------------------------
    # NODE 1: DECISION LLM
    # -----------------------------------------------------

    def decision_node(
        state: NetworkFaultAgentState,
    ) -> dict[str, Any]:
        """Select the next tool based on the question and observations."""

        iteration_count = state.get("iteration_count", 0)
        max_iterations = state.get("max_iterations", MAX_ITERATIONS)

        if iteration_count >= max_iterations:
            return {
                "selected_tool": "finish",
                "tool_arguments": {},
                "decision_reason": (
                    "Maximum tool execution limit reached. "
                    "Generate the final response using collected evidence."
                ),
            }

        question = state["question"]
        user_features = state.get("user_features")
        previous_results = state.get("tool_results", [])

        attempted_tools = _get_attempted_tools(previous_results)

        available_tools = _get_available_tools(
            user_features,
            previous_results,
        )

        if not available_tools:
            return {
                "selected_tool": "finish",
                "tool_arguments": {},
                "decision_reason": (
                    "All applicable tools have already been executed. "
                    "Generate the final response using collected evidence."
                ),
            }

        decision_prompt = f"""
You are the Decision LLM of a Network Fault Support Assistant.

Your responsibility is to investigate network problems by selecting
the most appropriate tool based on the user's question and previous
tool observations.

AVAILABLE TOOLS:

1. chroma
   Search technical network documentation.
   Use for troubleshooting instructions, explanations,
   error descriptions, and technical evidence.

2. neo4j
   Search the network knowledge graph.
   Use for network events, devices, faults, possible causes,
   diagnostic procedures, and relationships.

3. ml
   Predict fault severity using actual structured network telemetry.
   Use only when real structured features are provided.

4. request_input
   Request missing structured network telemetry when the user
   explicitly asks for an ML severity prediction and no features
   have been provided.
   This is an action, NOT an executable tool.

5. finish
   Finish when sufficient evidence has been collected
   or no additional investigation is useful.

IMPORTANT TOOL-SELECTION RULES:

- Select tools dynamically according to the user's question.
- Do not call every tool automatically.
- Use previous tool results to decide what information is still missing.
- Do not select a tool that has already been executed.
- Select another available tool when additional evidence is needed.
- Use ChromaDB for technical explanations and troubleshooting guidance.
- Use Neo4j for relationships between devices, faults, causes, and procedures.
- Use ML when actual structured network measurements are available
  and severity prediction is relevant.
- Never invent telemetry values.
- Do not treat possible causes as confirmed diagnoses.
- Finish when the available evidence is sufficient.
- Never exceed the maximum tool-call limit.

AVAILABLE TOOLS FOR THIS DECISION:
{_serialize(available_tools)}

TOOLS ALREADY EXECUTED:
{_serialize(sorted(attempted_tools))}

USER QUESTION:
{question}

AVAILABLE STRUCTURED ML FEATURES:
{_serialize(user_features)}

PREVIOUS TOOL RESULTS:
{_serialize(previous_results)}

EXECUTIONS COMPLETED:
{iteration_count}/{max_iterations}

Choose one action:
- chroma
- neo4j
- ml
- request_input
- finish

IMPORTANT:
- Choose request_input when severity prediction is explicitly
  requested but structured ML features are missing.
- Do not choose request_input for ordinary troubleshooting questions.
- If ML features are available and severity prediction is requested,
  choose ml.
- request_input is an action, not a tool execution.
"""

        try:
            decision = decision_chain.invoke([
                SystemMessage(
                    content=(
                        "You are a careful network troubleshooting "
                        "agent that selects tools based on evidence."
                    )
                ),
                HumanMessage(content=decision_prompt),
            ])

            selected_tool = decision.tool
            reason = decision.reason
            arguments: dict[str, Any] = {}
            if selected_tool == "request_input":
                # If features already exist, execute ML instead.
                if user_features:
                    selected_tool = "ml"
                    reason = (
                        "Structured network features are already available. "
                        "Executing the ML severity prediction."
                    )
                else:
                    requested_input = (
                        "To predict network fault severity, I need actual "
                        "structured network telemetry compatible with the "
                        "trained ML model. Please provide the feature dictionary "
                        "or a telemetry record matching the ML model's input "
                        "features. I cannot generate a prediction from the "
                        "problem description alone."
                    )
                    return {
                        "selected_tool": "finish",
                        "tool_arguments": {},
                        "decision_reason": reason,
                        "needs_input": True,
                        "requested_input": requested_input,
                    }

# Never execute ML without actual structured features.
            if selected_tool == "ml" and not user_features:
                    requested_input = (
                    "To predict network fault severity, I need actual "
                    "structured network telemetry compatible with the "
                    "trained ML model. Please provide the feature dictionary "
                    "or a telemetry record matching the ML model's input "
                    "features. I cannot generate a prediction from the "
                    "problem description alone."
                    )

                    return {
                    "selected_tool": "finish",
                    "tool_arguments": {},
                    "decision_reason": reason,
                    "needs_input": True,
                    "requested_input": requested_input,
                    }
 

            # Do not execute a tool that has already been used.
            if selected_tool in attempted_tools:
                fallback_tool = _fallback_tool(
                    question,
                    available_tools,
                )

                reason = (
                    f"The Decision LLM selected {selected_tool}, "
                    f"but that tool has already been executed. "
                    f"Selecting {fallback_tool} instead."
                    if fallback_tool != "finish"
                    else "No unused tools remain."
                )

                selected_tool = fallback_tool

            # ML cannot run without actual structured features.
            if selected_tool == "ml" and not user_features:
                selected_tool = "finish"
                reason = (
                    "ML prediction requires actual structured network "
                    "features, but none were provided."
                )

            if selected_tool == "chroma":
                arguments = {
                    "query": (decision.query or question).strip(),
                    "top_k": decision.top_k,
                }

            elif selected_tool == "neo4j":
                arguments = {
                    "question": (decision.query or question).strip(),
                    "limit": decision.limit,
                }

            elif selected_tool == "ml":
                arguments = {
                    "features": user_features,
                }

            return {
                "selected_tool": selected_tool,
                "tool_arguments": arguments,
                "decision_reason": reason,
            }

        except Exception as exc:
            return {
                "selected_tool": "finish",
                "tool_arguments": {},
                "decision_reason": (
                    f"Decision LLM failed: {type(exc).__name__}: {exc}"
                ),
                "errors": [{
                    "stage": "decision",
                    "error": f"{type(exc).__name__}: {exc}",
                }],
            }

    # -----------------------------------------------------
    # NODE 2: TOOL EXECUTION
    # -----------------------------------------------------

    def tool_node(
        state: NetworkFaultAgentState,
    ) -> dict[str, Any]:
        """Execute the selected tool and save its output."""

        tool_name = state["selected_tool"]
        arguments = state.get("tool_arguments", {})
        iteration = state.get("iteration_count", 0) + 1

        result = execute_tool(
            tool_name=tool_name,
            arguments=arguments,
            user_features=state.get("user_features"),
        )

        success = result["success"]
        data = result.get("data")

        tool_record = {
            "tool": tool_name,
            "arguments": arguments,
            "iteration": iteration,
            "status": "success" if success else "failed",
            "error": result.get("error"),
        }

        result_record = {
            "tool": tool_name,
            "success": success,
            "data": data,
            "error": result.get("error"),
            "iteration": iteration,
        }

        new_sources = (
            _extract_sources(tool_name, data)
            if success and isinstance(data, dict)
            else []
        )

        # Deduplicate against sources already collected.
        existing_source_keys = {
            _source_key(source)
            for source in state.get("sources", [])
        }

        unique_sources = []
        for source in new_sources:
            key = _source_key(source)

            if key not in existing_source_keys:
                unique_sources.append(source)
                existing_source_keys.add(key)

        updates: dict[str, Any] = {
            "iteration_count": iteration,
            "tool_calls": [tool_record],
            "tool_results": [result_record],
            "sources": unique_sources,
        }

        if not success:
            updates["errors"] = [{
                "stage": "tool_execution",
                "tool": tool_name,
                "iteration": iteration,
                "error": result.get("error"),
            }]

        return updates

    # -----------------------------------------------------
    # NODE 3: OBSERVATION
    # -----------------------------------------------------

    def observation_node(
        state: NetworkFaultAgentState,
    ) -> dict[str, Any]:
        """Record the latest tool observation for the next decision."""

        results = state.get("tool_results", [])

        if not results:
            return {}

        latest = results[-1]

        observation = {
            "tool": latest["tool"],
            "success": latest["success"],
            "iteration": latest["iteration"],
            "result": latest.get("data"),
            "error": latest.get("error"),
        }

        message = AIMessage(
            content=(
                "TOOL OBSERVATION:\n"
                + _serialize(observation)
            )
        )

        return {
            "messages": [message],
        }

    # -----------------------------------------------------
    # NODE 4: FINAL GENERATION LLM
    # -----------------------------------------------------

    def generation_node(
        state: NetworkFaultAgentState,
    ) -> dict[str, Any]:
        """Generate the final grounded troubleshooting response."""

        question = state["question"]
        results = state.get("tool_results", [])
        sources = state.get("sources", [])
        errors = state.get("errors", [])
        # Do not ask the generation LLM to invent an input request.
        # Return the structured request created by the decision node.
        if state.get("needs_input", False):
            answer = state.get("requested_input", "")

            return {
                "final_answer": answer,
                "status": "awaiting_input",
                "messages": [
                AIMessage(content=answer)
                ],
            }
        generation_prompt = f"""
You are the final response generator of a Network Fault Support Assistant.

Answer the user's question using the evidence collected by the tools.

USER QUESTION:
{question}

TOOL RESULTS:
{_serialize(results)}

AVAILABLE SOURCES:
{_serialize(sources)}

EXECUTION ERRORS:
{_serialize(errors)}

DECISION REASON:
{state.get("decision_reason", "")}


RESPONSE REQUIREMENTS:

1. Answer the user's actual question directly.
2. Focus on the exact network problem described.
3. Explain relevant network faults and possible causes.
4. Distinguish confirmed observations from possible explanations.
5. Never present a possible cause as a confirmed diagnosis.
6. Never invent measurements, predictions, or technical evidence.
7. Use retrieved documentation and graph sources when available.
8. Include source titles and URLs where available.
9. If no evidence was retrieved, clearly communicate this limitation.

EVIDENCE AND RELEVANCE RULES:

- Focus on the exact problem described in the user's question.
- Do not introduce unrelated networking topics.
- Distinguish packet loss from latency, jitter, and bandwidth.
- Mention related concepts only when they help explain the problem.
- Separate retrieved evidence from possible explanations.
- Do not claim that a possible cause is a confirmed diagnosis.
- Give troubleshooting steps that directly address the user's issue.
- Do not invent causes, measurements, tests, or source details.

OUTPUT FORMAT:

- Summary
- Findings supported by retrieved evidence
- Possible causes
- Recommended troubleshooting steps
- Sources

Include an ML Prediction section only if an ML prediction was actually requested or executed.

Do not include a Request for Input section unless additional information is genuinely necessary to answer the user's request.

Do not ask for telemetry during general troubleshooting.

Write a clear and technically accurate response.
"""

        try:
            response = generation_llm.invoke([
                SystemMessage(
                    content=(
                        "You are a careful network support engineer. "
                        "Never fabricate evidence or claim uncertain "
                        "causes are confirmed."
                    )
                ),
                HumanMessage(content=generation_prompt),
            ])

            answer = (
                response.content
                if isinstance(response.content, str)
                else _serialize(response.content)
            )

            return {
                "final_answer": answer,
                "status": "completed",
                "messages": [
                    AIMessage(content=answer)
                ],
            }

        except Exception as exc:
            fallback = (
                "The agent collected evidence, but the final response "
                "generator encountered an error.\n\n"
                f"Question: {question}\n\n"
                f"Evidence:\n{_serialize(results)}\n\n"
                f"Sources:\n{_serialize(sources)}\n\n"
                f"Generation error: {type(exc).__name__}: {exc}"
            )

            return {
                "final_answer": fallback,
                "status": "failed",
                "errors": [{
                    "stage": "generation",
                    "error": f"{type(exc).__name__}: {exc}",
                }],
            }

    # -----------------------------------------------------
    # CONDITIONAL ROUTING
    # -----------------------------------------------------

    def route_after_decision(
        state: NetworkFaultAgentState,
    ) -> Literal["tool_node", "generation_node"]:
        """Choose tool execution or final response generation."""

        if state.get("selected_tool") == "finish":
            return "generation_node"

        if (
            state.get("iteration_count", 0)
            >= state.get("max_iterations", MAX_ITERATIONS)
        ):
            return "generation_node"

        return "tool_node"

    # -----------------------------------------------------
    # BUILD LANGGRAPH
    # -----------------------------------------------------

    graph = StateGraph(NetworkFaultAgentState)

    graph.add_node("decision_node", decision_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("observation_node", observation_node)
    graph.add_node("generation_node", generation_node)

    graph.add_edge(START, "decision_node")

    graph.add_conditional_edges(
        "decision_node",
        route_after_decision,
        {
            "tool_node": "tool_node",
            "generation_node": "generation_node",
        },
    )

    graph.add_edge("tool_node", "observation_node")
    graph.add_edge("observation_node", "decision_node")
    graph.add_edge("generation_node", END)

    return graph.compile()
