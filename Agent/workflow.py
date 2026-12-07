"""LangGraph workflow following the target architecture:

    User question -> Decision LLM -> (tool needed?)
        yes -> tool -> observe -> back to Decision LLM   (max 5 calls)
        no  -> Generation LLM -> grounded answer
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from Agent.state import NetworkFaultAgentState
from Agent.tools import TOOL_REGISTRY, describe_tools, execute_tool

logger = logging.getLogger(__name__)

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


def compact(tool: str, data: Any, text_limit: int = 200) -> dict[str, Any]:
    """Short, structured (JSON-able) view of a tool result for the LLM prompts."""
    if not isinstance(data, dict):
        return {"value": _clip(data, text_limit)}

    if tool == "chroma":
        docs = data.get("documents", [])
        return {
            "result_count": len(docs),
            "documents": [
                {
                    "source": d.get("source"),
                    "topic": d.get("topic"),
                    "text": _clip(d.get("text", ""), text_limit),
                }
                for d in docs
            ],
        }

    if tool == "neo4j":
        nodes = []
        for node in data.get("nodes", []):
            labels = node.get("labels") or ["Node"]
            if "Source" in labels:  # citations are reported separately
                continue
            props = node.get("properties", {})
            detail = props.get("instructions") or props.get("description")
            item = {"type": labels[0], "name": _node_name(node)}
            if detail:
                item["detail"] = _clip(detail, text_limit)
            nodes.append(item)

        relationships = []
        for rel in data.get("relationships", []):
            if rel.get("type") == "SUPPORTED_BY" or "start" not in rel or "end" not in rel:
                continue  # SUPPORTED_BY is only a citation link
            item = {
                "from": _node_name(rel["start"]),
                "relation": rel["type"],
                "to": _node_name(rel["end"]),
            }
            note = rel.get("properties", {}).get("qualification")
            if note:
                item["note"] = _clip(note, text_limit)
            relationships.append(item)

        return {
            "nodes": nodes[:20],
            "relationships": relationships[:25],
            "ambiguous_match": bool(data.get("ambiguous")),
        }

    if tool == "ml":
        return {
            key: data.get(key)
            for key in ("predicted_severity", "severity_description", "probabilities", "model_used")
        }

    return {"value": _clip(_json(data), text_limit)}


def _observation(result: dict[str, Any], text_limit: int = 200) -> dict[str, Any]:
    """One tool result as the structured record the Decision LLM reads."""
    record: dict[str, Any] = {
        "iteration": result["iteration"],
        "tool": result["tool"],
        "success": result["success"],
    }
    if result["success"]:
        record["result"] = compact(result["tool"], result["data"], text_limit)
    else:
        record["error"] = result["error"]
    return record


def _footer(state: NetworkFaultAgentState) -> str:
    """Facts added by code (not by the LLM): the sources list and any limit note."""
    parts = []

    sources = state.get("sources", [])
    if sources:
        lines = []
        for src in sources:
            if src.get("type") == "graph_source":
                line = f"- {src.get('title') or src.get('source_id')}"
                if src.get("publisher"):
                    line += f" ({src['publisher']})"
                if src.get("url"):
                    line += f" - {src['url']}"
            else:
                line = f"- {src.get('source')}"
                if src.get("topic"):
                    line += f" (topic: {src['topic']})"
            if line not in lines:
                lines.append(line)
        parts.append("Sources:\n" + "\n".join(lines))

    if state.get("limit_reached"):
        calls = state.get("tool_calls", [])
        used = {c["tool"] for c in calls}
        failed = sorted({c["tool"] for c in calls if c["status"] == "failed"})
        not_used = [t for t in ("chroma", "neo4j") if t not in used]
        if state.get("user_features") and "ml" not in used:
            not_used.append("ml")
        note = (
            f"Note: the investigation stopped after {state.get('iteration_count', 0)} tool "
            f"call(s) because the limit of {state.get('max_iterations')} was reached, "
            "so some questions may remain unresolved."
        )
        if not_used:
            note += f" Not consulted: {', '.join(not_used)}."
        if failed:
            note += f" Failed tools: {', '.join(failed)}."
        parts.append(note)

    return "\n\n".join(parts)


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

    def decide(state: NetworkFaultAgentState) -> dict[str, Any]:
        question = state["question"]
        features = state.get("user_features")
        calls = state.get("tool_calls", [])
        used = state.get("iteration_count", 0)
        limit = state.get("max_iterations", MAX_ITERATIONS)

        if used >= limit:
            return finish("Tool-call limit reached.", limit_reached=True)

        done = "\n".join(
            f"{c['iteration']}. {c['tool']} {_json(c['arguments']) if c['tool'] != 'ml' else ''}"
            f" -> {c['status']}"
            for c in calls
        ) or "none yet"
        observations = "\n".join(
            m.content for m in state.get("messages", []) if isinstance(m, ToolMessage)
        ) or "none yet"

        prompt = f"""You decide the next step for a network fault support assistant.

Tools (use the name before the colon):
{describe_tools()}

Other actions:
- request_input: ask the user for telemetry, only if they explicitly want a severity prediction and none was provided.
- finish: the evidence is enough to answer.

Rules:
- Use previous observations to decide what is still missing.
- If a result was empty or weak, retry the same tool with a DIFFERENT, more specific query.
- If the graph shows related devices, faults or causes, you may search for one of them next.
- Never repeat an identical call. Never invent telemetry. Possible causes are not confirmed diagnoses.
- For troubleshooting questions, use BOTH chroma (documentation) and neo4j (graph) before finishing, unless one of them failed or returned nothing.
- Finish as soon as you can answer well.

QUESTION: {question}
TELEMETRY PROVIDED: {"yes" if features else "no"}
CALLS USED: {used}/{limit}
CALLS SO FAR:
{done}

OBSERVATIONS (one JSON record per tool call):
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
            # The model repeated an earlier call. Use a source it has not tried yet
            # (with the user's own question) rather than stopping with evidence missing.
            tried = {c["tool"] for c in calls}
            untried = [t for t in ("chroma", "neo4j") if t not in tried]
            if not untried:
                return finish(
                    f"The model repeated an earlier {tool} call and every source was already used.",
                    **extra,
                )
            repeated = tool
            tool = untried[0]
            arguments = _build_arguments(ToolDecision(tool=tool, reason=""), tool, question, features)
            reason = f"The model repeated an earlier {repeated} call, so {tool} was used instead because it has not been consulted yet."

        return {
            "selected_tool": tool,
            "tool_arguments": arguments,
            "decision_reason": reason,
            **extra,
        }

    def decision_node(state: NetworkFaultAgentState) -> dict[str, Any]:
        """Run the decision and log it: iteration, action, reasoning, tool input."""
        update = decide(state)
        step = state.get("iteration_count", 0) + 1
        action = update["selected_tool"]
        if update.get("needs_input"):
            action = "request_input"
        logger.info(
            "[iter %d/%d] action=%s | reason=%s | input=%s",
            step,
            state.get("max_iterations", MAX_ITERATIONS),
            action,
            _clip(update.get("decision_reason", ""), 200),
            _clip(json.dumps(update.get("tool_arguments", {}), default=str), 300),
        )
        if update["selected_tool"] != "finish":
            update["messages"] = [AIMessage(
                content=update.get("decision_reason", ""),
                tool_calls=[{
                    "name": TOOL_REGISTRY[update["selected_tool"]].name,
                    "args": update["tool_arguments"],
                    "id": f"call_{step}",
                }],
            )]
        return update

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

        logger.info(
            "[iter %d] output tool=%s status=%s | %s",
            iteration,
            tool,
            "success" if success else "failed",
            _clip(json.dumps(compact(tool, data, 120), default=str) if success else error, 400),
        )

        updates: dict[str, Any] = {
            "iteration_count": iteration,
            "tool_calls": [{
                "tool": tool,
                "arguments": arguments,
                "iteration": iteration,
                "reason": state.get("decision_reason", ""),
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
        """Add the latest result to the conversation as a short structured (JSON) ToolMessage."""
        result = state["tool_results"][-1]
        content = json.dumps(_observation(result), ensure_ascii=False, default=str)
        return {"messages": [ToolMessage(
            content=content,
            tool_call_id=f"call_{result['iteration']}",
            name=TOOL_REGISTRY[result["tool"]].name,
        )]}

    # ---- Node 4: Generation LLM -----------------------------------------------

    def generation_node(state: NetworkFaultAgentState) -> dict[str, Any]:
        question = state["question"]
        results = state.get("tool_results", [])
        needs_input = state.get("needs_input", False)
        requested = state.get("requested_input", "")
        limit_reached = state.get("limit_reached", False)
        status = "awaiting_input" if needs_input else "completed"

        # Nothing retrieved and we are only waiting for input: don't guess.
        if needs_input and not any(r["success"] for r in results):
            return {"final_answer": requested, "status": status, "messages": [AIMessage(content=requested)]}

        evidence = _json([_observation(r, text_limit=500) for r in results]) if results else "[]"

        prompt = f"""Answer the user's network question using ONLY the evidence below.

QUESTION: {question}

EVIDENCE (JSON, one record per tool call; an empty list means nothing was retrieved):
{evidence}

STOPPED BY CALL LIMIT: {"yes" if limit_reached else "no"}

Rules:
- Use only facts, causes and steps that appear in the evidence. Do NOT add causes or steps from your own knowledge.
- Troubleshooting steps must come from a "Procedure" node, a relationship note, or document text in the evidence. Do not repeat a step.
- A cause marked as possible is never a confirmed diagnosis. Keep findings and possible causes separate.
- Do not invent measurements, predictions, numbers or sources.
- If the evidence is empty, failed or does not answer part of the question, say so plainly.
- If STOPPED BY CALL LIMIT is yes, say in the Summary what was found and what is still unresolved.
- Include an ML prediction section only if an ML prediction is in the evidence.
- Do NOT write a Sources section; it is added automatically.

Format: Summary, Findings from evidence, Possible causes, Recommended troubleshooting steps.
"""
        errors: dict[str, Any] = {}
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
            errors = {"errors": [{"stage": "generation", "error": error}]}

        footer = _footer(state)
        if footer:
            answer = f"{answer}\n\n{footer}"
        if needs_input and requested:
            answer = f"{answer}\n\n{requested}"
        return {"final_answer": answer, "status": status, "messages": [AIMessage(content=answer)], **errors}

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
