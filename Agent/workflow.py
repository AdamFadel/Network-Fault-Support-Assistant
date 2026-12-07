"""LangGraph workflow following the target architecture:

    User question -> Decision LLM -> (tool needed?)
        yes -> tool -> observe -> back to Decision LLM   (max 5 calls)
        no  -> Generation LLM -> grounded answer
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from Agent.state import NetworkFaultAgentState
from Agent.tools import execute_tool

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# `or` (not a getenv default) so an empty value in .env still falls back.
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL") or "qwen2.5:3b"

try:
    MAX_ITERATIONS = min(max(int(os.getenv("MAX_ITERATIONS") or 5), 1), 5)
except ValueError:
    MAX_ITERATIONS = 5

REQUEST_INPUT_MESSAGE = (
    "To predict fault severity I need real structured network telemetry that "
    "matches the trained model's input features (a feature dictionary or a "
    "telemetry record). I cannot predict from a text description alone."
)


# ---------------------------------------------------------------- decision schema

class ToolDecision(BaseModel):
    """What the Decision LLM returns each step."""

    tool: Literal["chroma", "neo4j", "ml", "request_input", "finish"]
    reason: str = Field(description="Why this action was chosen.")
    query: str | None = Field(default=None, description="Query for chroma or neo4j.")
    top_k: int = Field(default=3, ge=1, le=10)
    limit: int = Field(default=10, ge=1, le=50)


# ---------------------------------------------------------------- helpers

def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, indent=2)


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _node_name(node: dict[str, Any]) -> str:
    props = node.get("properties", {})
    return str(props.get("name") or props.get("title") or props.get("source_id") or "?")


def summarize(tool: str, data: Any, text_limit: int = 200) -> str:
    """Short plain-text view of a tool result (used in prompts)."""
    if not isinstance(data, dict):
        return _clip(data, text_limit)

    if tool == "chroma":
        docs = data.get("documents", [])
        if not docs:
            return "No documents found."
        return "\n".join(
            f"- [{d.get('source')} | {d.get('topic')}] {_clip(d.get('text', ''), text_limit)}"
            for d in docs
        )

    if tool == "neo4j":
        nodes, rels = data.get("nodes", []), data.get("relationships", [])
        if not nodes:
            return "No matching graph nodes."
        node_part = ", ".join(
            f"{(n.get('labels') or ['Node'])[0]}:{_node_name(n)}" for n in nodes[:15]
        )
        rel_part = "; ".join(
            f"{_node_name(r['start'])} -[{r['type']}]-> {_node_name(r['end'])}"
            for r in rels[:15]
            if "start" in r and "end" in r
        )
        note = " (ambiguous match)" if data.get("ambiguous") else ""
        return f"Nodes: {node_part}\nRelationships: {rel_part or 'none'}{note}"

    if tool == "ml":
        return (
            f"Predicted severity {data.get('predicted_severity')} "
            f"({data.get('severity_description')}), "
            f"probabilities {data.get('probabilities')}"
        )

    return _clip(_json(data), text_limit)


def extract_sources(tool: str, data: dict[str, Any]) -> list[dict[str, Any]]:
    """Pull citation info out of a successful tool result."""
    sources: list[dict[str, Any]] = []
    if tool == "chroma":
        for doc in data.get("documents", []):
            if doc.get("source"):
                sources.append({
                    "type": "document",
                    "source": doc["source"],
                    "topic": doc.get("topic"),
                    "chunk_index": doc.get("chunk_index"),
                })
    elif tool == "neo4j":
        for item in data.get("sources", []):
            props = item.get("properties", {})
            sources.append({
                "type": "graph_source",
                "source_id": props.get("source_id"),
                "title": props.get("title"),
                "url": props.get("url"),
                "publisher": props.get("publisher"),
            })
    return sources


def _source_key(source: dict[str, Any]) -> tuple:
    return tuple(source.get(k) for k in ("type", "source", "source_id", "url", "chunk_index"))


def _call_key(tool: str, arguments: dict[str, Any]) -> str:
    return f"{tool}:{json.dumps(arguments, sort_keys=True, default=str)}"


def _build_arguments(decision: ToolDecision, tool: str, question: str, features) -> dict[str, Any]:
    query = (decision.query or question).strip()
    if tool == "chroma":
        return {"query": query, "top_k": decision.top_k}
    if tool == "neo4j":
        return {"question": query, "limit": decision.limit}
    return {"features": features}  # ml


# ---------------------------------------------------------------- workflow

def build_workflow(decision_llm=None, generation_llm=None):
    """Build and compile the LangGraph workflow."""

    if decision_llm is None:
        if LLM_PROVIDER != "ollama":
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Only 'ollama' is supported; "
                "pass your own decision_llm to use another model."
            )
        from langchain_ollama import ChatOllama  # lazy: only needed here

        decision_llm = ChatOllama(model=LLM_MODEL, temperature=0)

    generation_llm = generation_llm or decision_llm
    decision_chain = decision_llm.with_structured_output(ToolDecision)

    # ---- Node 1: Decision LLM -------------------------------------------------

    def finish(reason: str, **extra: Any) -> dict[str, Any]:
        return {"selected_tool": "finish", "tool_arguments": {}, "decision_reason": reason, **extra}

    def decision_node(state: NetworkFaultAgentState) -> dict[str, Any]:
        question = state["question"]
        features = state.get("user_features")
        calls = state.get("tool_calls", [])
        used = state.get("iteration_count", 0)
        limit = state.get("max_iterations", MAX_ITERATIONS)

        if used >= limit:
            return finish("Tool-call limit reached.")

        done = "\n".join(
            f"{c['iteration']}. {c['tool']} {_json(c['arguments']) if c['tool'] != 'ml' else ''}"
            f" -> {c['status']}"
            for c in calls
        ) or "none yet"
        observations = "\n\n".join(state.get("observations", [])) or "none yet"

        prompt = f"""You decide the next step for a network fault support assistant.

Actions:
- chroma: search troubleshooting documentation (explanations, fix steps).
- neo4j: search the knowledge graph (devices, faults, possible causes, procedures, relationships).
- ml: predict fault severity. Only possible when structured telemetry is provided.
- request_input: ask the user for telemetry, only if they explicitly want a severity prediction and none was provided.
- finish: the evidence is enough to answer.

Rules:
- Use previous observations to decide what is still missing.
- If a result was empty or weak, retry the same tool with a DIFFERENT, more specific query.
- If the graph shows related devices, faults or causes, you may search for one of them next.
- Never repeat an identical call. Never invent telemetry. Possible causes are not confirmed diagnoses.
- Finish as soon as you can answer well.

QUESTION: {question}
TELEMETRY PROVIDED: {"yes" if features else "no"}
CALLS USED: {used}/{limit}
CALLS SO FAR:
{done}

OBSERVATIONS:
{observations}
"""
        extra: dict[str, Any] = {}
        try:
            decision = decision_chain.invoke([
                SystemMessage(content="You are a careful network troubleshooting agent."),
                HumanMessage(content=prompt),
            ])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            extra["errors"] = [{"stage": "decision", "error": error}]
            if calls:
                return finish(f"Decision LLM failed ({error}); answering with collected evidence.", **extra)
            decision = ToolDecision(
                tool="chroma",
                reason=f"Decision LLM failed ({error}); defaulting to a document search.",
            )

        tool, reason = decision.tool, decision.reason

        # request_input and ml both need real telemetry.
        if tool == "request_input":
            tool = "ml"
        if tool == "ml" and not features:
            return finish(
                reason,
                needs_input=True,
                requested_input=REQUEST_INPUT_MESSAGE,
                **extra,
            )

        # Never answer without having looked at anything.
        if tool == "finish" and not calls:
            tool, reason = "chroma", "At least one evidence lookup is required before answering."

        if tool == "finish":
            return finish(reason, **extra)

        arguments = _build_arguments(decision, tool, question, features)
        if _call_key(tool, arguments) in {_call_key(c["tool"], c["arguments"]) for c in calls}:
            return finish("This exact call was already made, so it cannot add information.", **extra)

        return {
            "selected_tool": tool,
            "tool_arguments": arguments,
            "decision_reason": reason,
            **extra,
        }

    # ---- Node 2: tool execution ----------------------------------------------

    def tool_node(state: NetworkFaultAgentState) -> dict[str, Any]:
        tool = state["selected_tool"]
        arguments = state.get("tool_arguments", {})
        iteration = state.get("iteration_count", 0) + 1

        result = execute_tool(tool, arguments, user_features=state.get("user_features"))
        success, data, error = result["success"], result.get("data"), result.get("error")

        seen = {_source_key(s) for s in state.get("sources", [])}
        new_sources = []
        if success and isinstance(data, dict):
            for source in extract_sources(tool, data):
                if _source_key(source) not in seen:
                    seen.add(_source_key(source))
                    new_sources.append(source)

        updates: dict[str, Any] = {
            "iteration_count": iteration,
            "tool_calls": [{
                "tool": tool,
                "arguments": arguments,
                "iteration": iteration,
                "status": "success" if success else "failed",
                "error": error,
            }],
            "tool_results": [{
                "tool": tool,
                "success": success,
                "data": data,
                "error": error,
                "iteration": iteration,
            }],
            "sources": new_sources,
        }
        if not success:
            updates["errors"] = [{
                "stage": "tool_execution",
                "tool": tool,
                "iteration": iteration,
                "error": error,
            }]
        return updates

    # ---- Node 3: observe ------------------------------------------------------

    def observation_node(state: NetworkFaultAgentState) -> dict[str, Any]:
        """Turn the latest result into a short note for the Decision LLM."""
        result = state["tool_results"][-1]
        if result["success"]:
            body = summarize(result["tool"], result["data"])
        else:
            body = f"FAILED: {result['error']}"
        return {"observations": [f"[{result['iteration']}] {result['tool']}:\n{body}"]}

    # ---- Node 4: Generation LLM -----------------------------------------------

    def generation_node(state: NetworkFaultAgentState) -> dict[str, Any]:
        question = state["question"]
        results = state.get("tool_results", [])
        needs_input = state.get("needs_input", False)
        requested = state.get("requested_input", "")
        status = "awaiting_input" if needs_input else "completed"

        # Nothing retrieved and we are only waiting for input: don't guess.
        if needs_input and not any(r["success"] for r in results):
            return {"final_answer": requested, "status": status}

        evidence = "\n\n".join(
            f"[{r['tool']}] "
            + (summarize(r["tool"], r["data"], text_limit=600) if r["success"] else f"FAILED: {r['error']}")
            for r in results
        ) or "No evidence was retrieved."

        prompt = f"""Answer the user's network question using ONLY the evidence below.

QUESTION: {question}

EVIDENCE:
{evidence}

SOURCES:
{_json(state.get("sources", []))}

Rules:
- Answer the actual question; stay on the problem described.
- Separate what the evidence shows from possible causes. A possible cause is never a confirmed diagnosis.
- Do not invent measurements, predictions or source details.
- If evidence is missing or a tool failed, say so.
- Include an ML prediction section only if an ML prediction was made.

Format: Summary, Findings from evidence, Possible causes, Recommended troubleshooting steps, Sources (titles/URLs if available).
"""
        try:
            response = generation_llm.invoke([
                SystemMessage(content="You are a careful network support engineer. Never fabricate evidence."),
                HumanMessage(content=prompt),
            ])
            answer = response.content if isinstance(response.content, str) else _json(response.content)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            answer = f"The answer could not be generated ({error}).\n\nCollected evidence:\n{evidence}"
            status = "failed"
            extra = {"errors": [{"stage": "generation", "error": error}]}
        else:
            extra = {}

        if needs_input and requested:
            answer = f"{answer}\n\n{requested}"
        return {"final_answer": answer, "status": status, **extra}

    # ---- Routing & graph ------------------------------------------------------

    def route_after_decision(state: NetworkFaultAgentState) -> Literal["tool_node", "generation_node"]:
        if state.get("selected_tool") == "finish":
            return "generation_node"
        if state.get("iteration_count", 0) >= state.get("max_iterations", MAX_ITERATIONS):
            return "generation_node"
        return "tool_node"

    graph = StateGraph(NetworkFaultAgentState)
    graph.add_node("decision_node", decision_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("observation_node", observation_node)
    graph.add_node("generation_node", generation_node)

    graph.add_edge(START, "decision_node")
    graph.add_conditional_edges(
        "decision_node",
        route_after_decision,
        {"tool_node": "tool_node", "generation_node": "generation_node"},
    )
    graph.add_edge("tool_node", "observation_node")
    graph.add_edge("observation_node", "decision_node")
    graph.add_edge("generation_node", END)

    return graph.compile()
