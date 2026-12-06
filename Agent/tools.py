
"""Callable tools for the Network Fault Support Assistant.

Connects the LangGraph agent to:
1. ChromaDB semantic document retrieval.
2. Neo4j network knowledge graph.
3. ML network fault severity prediction.
"""

from __future__ import annotations
from typing import Any
from langchain_core.tools import tool
from ML.ml_predictor import predict_fault
from VectorDB.document_retriever import search_documents
from GraphDB.graph_queries import query_network_graph


@tool
def chroma_search_tool(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search technical network documentation using ChromaDB.

    Use this tool to retrieve troubleshooting instructions,
    technical explanations, and supporting documentation.

    Args:
        query: Natural-language search query.
        top_k: Maximum number of document chunks to retrieve.

    Returns:
        Retrieved document passages with source metadata and distances.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("ChromaDB query must be non-empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= 10
    ):
        raise ValueError("top_k must be between 1 and 10.")

    documents = search_documents(query=query.strip(), top_k=top_k)

    return {
        "tool": "chroma",
        "success": True,
        "result_count": len(documents),
        "documents": documents,
    }


@tool
def neo4j_graph_tool(
    question: str,
    limit: int = 10,
) -> dict[str, Any]:
    """Query the Neo4j network troubleshooting knowledge graph.

    Use this tool to find relationships between network events,
    devices, faults, possible causes, and troubleshooting procedures.

    The graph contains source-backed relationships. Possible causes
    must not be interpreted as confirmed diagnoses.

    Args:
        question: Natural-language network question.
        limit: Maximum number of matched nodes to expand.

    Returns:
        Matching nodes, relationships, sources, and ambiguity information.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Graph question must be non-empty.")

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= 50
    ):
        raise ValueError("Graph limit must be between 1 and 50.")

    result = query_network_graph(
        question=question.strip(),
        limit=limit,
    )

    return {
        "tool": "neo4j",
        "success": True,
        **result,
    }


@tool
def ml_prediction_tool(
    features: dict[str, Any],
) -> dict[str, Any]:
    """Predict network fault severity using the trained ML model.

    Use this tool only when actual structured network features
    are available.

    The model predicts:
    0 = No fault / Normal
    1 = Moderate disruption
    2 = Severe network fault

    Never invent telemetry values or infer missing measurements
    from a natural-language description.

    Args:
        features: Dictionary containing observed network features.

    Returns:
        Predicted severity, class probabilities, and model name.
    """
    if not isinstance(features, dict) or not features:
        raise ValueError(
            "ML prediction requires actual structured network features."
        )

    result = predict_fault(features=features)

    return {
        "tool": "ml",
        "success": True,
        **result,
    }


# Central registry used by the LangGraph workflow.
TOOL_REGISTRY = {
    "chroma": chroma_search_tool,
    "neo4j": neo4j_graph_tool,
    "ml": ml_prediction_tool,
}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    user_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a selected tool and normalize its result.

    Tool exceptions are isolated so that one failed tool does not
    automatically terminate the complete agent workflow.
    """

    if tool_name not in TOOL_REGISTRY:
        return {
            "tool": tool_name,
            "success": False,
            "data": None,
            "error": f"Unknown tool: {tool_name}",
        }

    if not isinstance(arguments, dict):
        return {
            "tool": tool_name,
            "success": False,
            "data": None,
            "error": "Tool arguments must be a dictionary.",
        }

    try:
        if tool_name == "chroma":
            result = chroma_search_tool.invoke(arguments)

        elif tool_name == "neo4j":
            result = neo4j_graph_tool.invoke(arguments)

        elif tool_name == "ml":
            features = (
                user_features
                if user_features is not None
                else arguments.get("features")
            )

            result = ml_prediction_tool.invoke({
                "features": features
            })

        return {
            "tool": tool_name,
            "success": True,
            "data": result,
            "error": None,
        }

    except Exception as exc:
        return {
            "tool": tool_name,
            "success": False,
            "data": None,
            "error": f"{type(exc).__name__}: {exc}",
        }