"""Tools the agent can call: ChromaDB, Neo4j and the ML model.

Backends are imported lazily, so importing the Agent package does not load
the embedding model or connect to a database, and one broken backend cannot
stop the other tools from working.
"""

from __future__ import annotations

from typing import Any, Callable


def _check_int(name: str, value: Any, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")


def chroma_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """Semantic search over the troubleshooting documents (ChromaDB)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("ChromaDB query must be a non-empty string.")
    _check_int("top_k", top_k, 1, 10)

    from VectorDB.document_retriever import search_documents

    documents = search_documents(query=query.strip(), top_k=top_k)
    return {"result_count": len(documents), "documents": documents}


def neo4j_search(question: str, limit: int = 10) -> dict[str, Any]:
    """Keyword search of the knowledge graph (devices, faults, causes, procedures).

    Possible causes in the graph are not confirmed diagnoses.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Graph question must be a non-empty string.")
    _check_int("limit", limit, 1, 50)

    from GraphDB.graph_queries import query_network_graph

    return query_network_graph(question=question.strip(), limit=limit)


def ml_predict(features: dict[str, Any]) -> dict[str, Any]:
    """Predict fault severity (0, 1, 2) from real structured features only."""
    if not isinstance(features, dict) or not features:
        raise ValueError("ML prediction requires actual structured network features.")

    from ML.ml_predictor import predict_fault

    return predict_fault(features=features)


# Looked up at call time, so tests can swap in fakes.
TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "chroma": chroma_search,
    "neo4j": neo4j_search,
    "ml": ml_predict,
}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    user_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one tool and return {tool, success, data, error}. Never raises."""

    def fail(message: str) -> dict[str, Any]:
        return {"tool": tool_name, "success": False, "data": None, "error": message}

    function = TOOL_REGISTRY.get(tool_name)
    if function is None:
        return fail(f"Unknown tool: {tool_name}")
    if not isinstance(arguments, dict):
        return fail("Tool arguments must be a dictionary.")

    if tool_name == "ml":
        # Real user telemetry always wins over anything the LLM produced.
        features = user_features if user_features is not None else arguments.get("features")
        arguments = {"features": features}

    try:
        data = function(**arguments)
    except Exception as exc:  # isolate tool failures from the workflow
        return fail(f"{type(exc).__name__}: {exc}")

    return {"tool": tool_name, "success": True, "data": data, "error": None}
