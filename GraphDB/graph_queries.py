"""Keyword graph search for the Neo4j-backed support knowledge graph."""
from __future__ import annotations

import re
from typing import Any

from neo4j import Driver

from GraphDB.graph_setup import create_driver
from GraphDB.graph_schema import NODE_KEYS


_STOP_WORDS = {
    "about", "after", "are", "can", "could", "does", "for", "from",
    "have", "help", "how", "into", "maybe", "network", "please", "should",
    "that", "the", "their", "then", "there", "these", "this", "what",
    "when", "where", "which", "with", "would",
}
_SEARCH_CYPHER = """
MATCH (node)
WITH node,
     [term IN $terms WHERE any(value IN
       [node.name, node.title, node.description, node.instructions,
        node.topic, node.device_type, node.publisher]
       WHERE value IS NOT NULL
         AND toLower(toString(value)) CONTAINS term)] AS matched_terms
WHERE size(matched_terms) > 0
WITH node, matched_terms
ORDER BY size(matched_terms) DESC
LIMIT $limit
OPTIONAL MATCH (node)-[relationship]-(neighbor)
OPTIONAL MATCH (node)-[:`SUPPORTED_BY`]-(source:Source)
RETURN node, matched_terms, relationship, neighbor,
       collect(DISTINCT source) AS sources
"""


def _search_terms(question: str) -> list[str]:
    """Normalize a question into useful search terms (including simple plurals)."""
    words = re.findall(r"[a-z0-9]+", question.casefold())
    terms = []
    for word in words:
        if len(word) < 3 or word in _STOP_WORDS:
            continue
        # Makes common forms such as "causes" and "faults" match singular
        # labels/descriptions without introducing a full NLP dependency.
        if word == "causes":
            word = "cause"
        elif word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith(("ches", "shes", "xes", "zes", "sses")):
            word = word[:-2]
        elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        if word not in terms:
            terms.append(word)
    return terms


def _node_data(node: Any) -> dict[str, Any]:
    labels = sorted(node.labels)
    properties = dict(node)
    return {"labels": labels, "properties": properties}


def _relationship_data(relationship: Any) -> dict[str, Any]:
    return {
        "type": relationship.type,
        "start": _node_data(relationship.start_node),
        "end": _node_data(relationship.end_node),
        "properties": dict(relationship),
    }


def _node_key(node_data: dict[str, Any]) -> tuple[str, str]:
    properties = node_data["properties"]
    for label in node_data["labels"]:
        key = NODE_KEYS.get(label)
        if key and key in properties:
            return label, str(properties[key])
    # Fallback only for unexpected nodes created outside this module.
    return node_data["labels"][0] if node_data["labels"] else "Node", str(properties)


def _read_matches(tx, terms: list[str], limit: int) -> list[dict[str, Any]]:
    # User text is passed only as parameters and never becomes Cypher syntax.
    result = tx.run(_SEARCH_CYPHER, terms=terms, limit=limit)
    return list(result)


def query_network_graph(
    question: str,
    driver: Driver | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Return matching nodes, one-hop relationships, citations, and ambiguity.

    The function performs lexical matching only; it does not ask an LLM to
    infer causes. Callers receive the source and evidence properties stored in
    the graph and can decide how to present them.

    Args:
        question: A non-empty natural-language question or search phrase.
        driver: Optional reusable Neo4j driver. If omitted, one is created from
            ``NEO4J_URI``, ``NEO4J_USER``, and ``NEO4J_PASSWORD`` and then closed.
        limit: Maximum number of matched nodes to expand (1–50).

    Returns:
        A dictionary with ``nodes``, ``relationships``, ``sources``, and
        ``results`` lists. ``ambiguous`` is true when multiple nodes tie for
        the highest keyword-match count. A valid query with no matches returns
        the same shape with empty lists.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 50:
        raise ValueError("limit must be an integer between 1 and 50.")

    terms = _search_terms(question)
    empty_result = {
        "question": question.strip(),
        "nodes": [],
        "relationships": [],
        "sources": [],
        "results": [],
        "ambiguous": False,
    }
    if not terms:
        return empty_result

    owns_driver = driver is None
    active_driver = driver or create_driver()
    try:
        with active_driver.session() as session:
            records = session.execute_read(_read_matches, terms, limit)
    finally:
        if owns_driver:
            active_driver.close()

    nodes: dict[tuple[str, str], dict[str, Any]] = {}
    relationships: dict[tuple[Any, ...], dict[str, Any]] = {}
    sources: dict[tuple[str, str], dict[str, Any]] = {}
    result_by_node: dict[tuple[str, str], dict[str, Any]] = {}

    for record in records:
        matched = _node_data(record["node"])
        matched_key = _node_key(matched)
        nodes[matched_key] = matched
        matched_result = result_by_node.setdefault(matched_key, {
            "matched_node": matched,
            "matched_terms": list(record["matched_terms"]),
            "connections": [],
        })

        neighbor = record["neighbor"]
        relationship = record["relationship"]
        if neighbor is not None and relationship is not None:
            neighbor_data = _node_data(neighbor)
            neighbor_key = _node_key(neighbor_data)
            nodes[neighbor_key] = neighbor_data
            rel_data = _relationship_data(relationship)
            start_key = _node_key(rel_data["start"])
            end_key = _node_key(rel_data["end"])
            rel_key = (
                rel_data["type"],
                start_key,
                end_key,
                rel_data["properties"].get("source_id"),
            )
            relationships[rel_key] = rel_data
            matched_result["connections"].append(rel_data)
            if "Source" in neighbor_data["labels"]:
                sources[neighbor_key] = neighbor_data

        for source in record["sources"]:
            if source is not None:
                source_data = _node_data(source)
                sources[_node_key(source_data)] = source_data

    results = list(result_by_node.values())

    # A matched Source is itself useful citation output, even though it is the
    # target of SUPPORTED_BY edges and therefore has no outgoing support link.
    for node_data in nodes.values():
        if "Source" in node_data["labels"]:
            sources[_node_key(node_data)] = node_data

    max_score = max((len(item["matched_terms"]) for item in results), default=0)
    top_matches = sum(len(item["matched_terms"]) == max_score for item in results)
    return {
        "question": question.strip(),
        "nodes": list(nodes.values()),
        "relationships": list(relationships.values()),
        "sources": list(sources.values()),
        "results": results,
        "ambiguous": top_matches > 1,
    }
