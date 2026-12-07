"""The three tools of the agent, as LangChain tools: ChromaDB, Neo4j and ML.

Each @tool function's name, docstring and arguments are what the Decision LLM
is told about the tool. Backends are imported lazily, so importing the Agent
package does not load the embedding model or connect to a database, and one
broken backend cannot stop the other tools from working.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool


def _check_int(name: str, value: Any, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")


@tool
def chroma_search_tool(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search the network troubleshooting documents (ChromaDB). Use it for explanations, error descriptions and troubleshooting steps. Returns text passages with their source."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("ChromaDB query must be a non-empty string.")
    _check_int("top_k", top_k, 1, 10)

    from VectorDB.document_retriever import search_documents

    documents = search_documents(query=query.strip(), top_k=top_k)
    return {"result_count": len(documents), "documents": documents}


@tool
def neo4j_graph_tool(question: str, limit: int = 10) -> dict[str, Any]:
    """Query the network knowledge graph (Neo4j). Use it for relationships between devices, events, faults, possible causes and diagnostic procedures. Possible causes are not confirmed diagnoses."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Graph question must be a non-empty string.")
    _check_int("limit", limit, 1, 50)

    from GraphDB.graph_queries import query_network_graph

    return query_network_graph(question=question.strip(), limit=limit)


@tool
def ml_prediction_tool(features: dict[str, Any]) -> dict[str, Any]:
    """Predict network fault severity (0 normal, 1 moderate, 2 severe) with the trained ML model. Only usable with real structured network features; never invent values."""
    if not isinstance(features, dict) or not features:
        raise ValueError("ML prediction requires actual structured network features.")

    from ML.ml_predictor import predict_fault

    return predict_fault(features=features)


# Name used by the Decision LLM -> tool. Looked up at call time (tests swap in fakes).
TOOL_REGISTRY: dict[str, Any] = {
    "chroma": chroma_search_tool,
    "neo4j": neo4j_graph_tool,
    "ml": ml_prediction_tool,
}


def describe_tools() -> str:
    """One line per tool, built from each tool's own description, for the prompt."""
    return "\n".join(f"- {name}: {t.description}" for name, t in TOOL_REGISTRY.items())


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    user_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one tool and return {tool, success, data, error}. Never raises."""

    def fail(message: str) -> dict[str, Any]:
        return {"tool": tool_name, "success": False, "data": None, "error": message}

    selected = TOOL_REGISTRY.get(tool_name)
    if selected is None:
        return fail(f"Unknown tool: {tool_name}")
    if not isinstance(arguments, dict):
        return fail("Tool arguments must be a dictionary.")

    if tool_name == "ml":
        # Real user telemetry always wins over anything the LLM produced.
        features = user_features if user_features is not None else arguments.get("features")
        arguments = {"features": features}

    try:
        data = selected.invoke(arguments)
    except Exception as exc:  # isolate tool failures from the workflow
        return fail(f"{type(exc).__name__}: {exc}")

    return {"tool": tool_name, "success": True, "data": data, "error": None}
