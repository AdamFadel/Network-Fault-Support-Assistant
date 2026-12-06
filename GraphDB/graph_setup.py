"""Connect to Neo4j, create the schema, and load source-backed graph data.

Run from the repository root to create constraints:
    python -m GraphDB.graph_setup

To load a JSON file, pass ``--data path/to/knowledge.json``. The file format is
``{"nodes": [{"label": ..., "properties": {...}}], "relationships": [...]}``.
See :func:`populate_graph` for the relationship fields and evidence rules.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

from GraphDB.graph_schema import NODE_KEYS, NODE_PROPERTIES, RELATIONSHIPS, SUPPORT_RELATIONSHIP


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

_NODE_LABELS = frozenset(NODE_KEYS)
_RELATIONSHIP_SIGNATURES = frozenset(RELATIONSHIPS)


def create_driver() -> Driver:
    """Create a Neo4j driver from the repository's ``NEO4J_*`` settings."""
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687").strip()
    username = os.getenv("NEO4J_USER", "neo4j").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()

    if not uri:
        raise ValueError("NEO4J_URI is empty. Set it in your environment or .env.")
    if not username:
        raise ValueError("NEO4J_USER is empty. Set it in your environment or .env.")
    if not password or password == "your_password_here":
        raise ValueError("Set a real NEO4J_PASSWORD in your .env file before connecting.")

    return GraphDatabase.driver(uri, auth=(username, password))


def create_schema(driver: Driver) -> int:
    """Create uniqueness constraints for every node's stable identifier.

    ``IF NOT EXISTS`` makes this safe to run repeatedly. Labels and property
    names come only from our local schema constants, never from user input.
    """
    statements = []
    for label, key in NODE_KEYS.items():
        constraint_name = f"{label.lower()}_{key}_unique"
        statements.append(
            f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
            f"FOR (node:`{label}`) REQUIRE node.`{key}` IS UNIQUE"
        )

    with driver.session() as session:
        def apply_constraints(tx):
            for statement in statements:
                tx.run(statement).consume()
            return len(statements)

        return session.execute_write(apply_constraints)


def _clean_node(node: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if not isinstance(node, dict):
        raise ValueError("Each node must be an object with 'label' and 'properties'.")
    label = node.get("label")
    properties = node.get("properties")
    if label not in _NODE_LABELS:
        raise ValueError(f"Unknown node label {label!r}; expected one of {sorted(_NODE_LABELS)}.")
    if not isinstance(properties, dict):
        raise ValueError(f"Properties for {label} must be an object.")

    key = NODE_KEYS[label]
    identity = properties.get(key)
    if not isinstance(identity, (str, int)) or not str(identity).strip():
        raise ValueError(f"A {label} node requires a non-empty {key!r}.")
    allowed = set(NODE_PROPERTIES[label]) | {key}
    unexpected = set(properties) - allowed
    if unexpected:
        raise ValueError(f"Unsupported properties for {label}: {sorted(unexpected)}")

    cleaned = {name: value for name, value in properties.items() if value is not None}
    cleaned[key] = str(identity).strip()
    for name, value in cleaned.items():
        if isinstance(value, list):
            if any(not isinstance(item, (str, int, float, bool)) for item in value):
                raise ValueError(f"{label}.{name} must be a flat list of simple values.")
        elif not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"{label}.{name} must be a simple Neo4j property value.")
    if label == "Source":
        url = cleaned.get("url")
        parsed_url = urlparse(url) if isinstance(url, str) else None
        if not parsed_url or parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("Every Source node must include its original HTTP or HTTPS 'url'.")
    return label, cleaned


def _clean_relationship(relationship: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(relationship, dict):
        raise ValueError("Each relationship must be an object.")
    start_label = relationship.get("start_label")
    end_label = relationship.get("end_label")
    relationship_type = relationship.get("type")
    signature = (start_label, relationship_type, end_label)
    if signature not in _RELATIONSHIP_SIGNATURES:
        raise ValueError(f"Unsupported relationship signature: {signature!r}.")

    start_key = NODE_KEYS[start_label]
    end_key = NODE_KEYS[end_label]
    start_id = relationship.get("start_id")
    end_id = relationship.get("end_id")
    source_id = relationship.get("source_id")
    evidence = relationship.get("evidence")
    if not all(isinstance(value, (str, int)) and str(value).strip()
               for value in (start_id, end_id, source_id)):
        raise ValueError("Each relationship requires start_id, end_id, and source_id.")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Each relationship requires a concise, source-grounded evidence note.")
    qualification = relationship.get("qualification", "documented possibility")
    if not isinstance(qualification, str) or not qualification.strip():
        raise ValueError("Relationship qualification must be a non-empty string.")

    return {
        "start_label": start_label,
        "start_key": start_key,
        "start_id": str(start_id).strip(),
        "type": relationship_type,
        "end_label": end_label,
        "end_key": end_key,
        "end_id": str(end_id).strip(),
        "source_id": str(source_id).strip(),
        "evidence": evidence.strip(),
        "qualification": qualification.strip(),
    }


def populate_graph(
    driver: Driver,
    nodes: Iterable[dict[str, Any]],
    relationships: Iterable[dict[str, Any]],
) -> dict[str, int]:
    """Upsert curated nodes and source-backed relationships.

    Node format::

        {"label": "Source", "properties": {
            "source_id": "cloudflare-dns", "title": "What is DNS",
            "url": "https://...", "publisher": "Cloudflare", "topic": "DNS"
        }}

    Relationship format::

        {"start_label": "Fault", "start_id": "dns-resolution-failure",
         "type": "POSSIBLE_CAUSE", "end_label": "Cause",
         "end_id": "dns-misconfiguration", "source_id": "cloudflare-dns",
         "evidence": "The cited source describes ..."}

    Each relationship's source must already exist as a Source node in Neo4j or
    be included in ``nodes``. Its evidence and qualification are saved directly
    on the relationship, and both endpoint nodes are linked to that Source.
    """
    cleaned_nodes = [_clean_node(node) for node in nodes]
    cleaned_relationships = [_clean_relationship(item) for item in relationships]
    def write_graph(tx):
        for label, properties in cleaned_nodes:
            key = NODE_KEYS[label]
            statement = (
                f"MERGE (node:`{label}` {{`{key}`: $identity}}) "
                "SET node += $properties"
            )
            tx.run(statement, identity=properties[key], properties=properties).consume()

        for item in cleaned_relationships:
            query = (
                f"MATCH (start:`{item['start_label']}` "
                f"{{`{item['start_key']}`: $start_id}}), "
                f"(end:`{item['end_label']}` "
                f"{{`{item['end_key']}`: $end_id}}), "
                "(source:Source {source_id: $source_id}) "
                f"MERGE (start)-[edge:`{item['type']}` "
                "{source_id: $source_id}]->(end) "
                "SET edge.evidence = $evidence, edge.qualification = $qualification "
                f"MERGE (start)-[:`{SUPPORT_RELATIONSHIP}`]->(source) "
                f"MERGE (end)-[:`{SUPPORT_RELATIONSHIP}`]->(source) "
                "RETURN count(edge) AS linked"
            )
            result = tx.run(
                query,
                start_id=item["start_id"],
                end_id=item["end_id"],
                source_id=item["source_id"],
                evidence=item["evidence"],
                qualification=item["qualification"],
            ).single()
            if not result or result["linked"] != 1:
                raise ValueError(
                    "Could not create relationship: confirm both endpoint nodes and "
                    f"Source {item['source_id']!r} exist or are in this import."
                )
        return {"nodes_processed": len(cleaned_nodes),
                "relationships_processed": len(cleaned_relationships)}

    with driver.session() as session:
        return session.execute_write(write_graph)


def load_json(path: Path) -> dict[str, Any]:
    """Read and validate the top-level shape of a graph import JSON file."""
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Graph import JSON must contain an object at the top level.")
    if not isinstance(data.get("nodes", []), list):
        raise ValueError("The 'nodes' field must be a list.")
    if not isinstance(data.get("relationships", []), list):
        raise ValueError("The 'relationships' field must be a list.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or populate the support knowledge graph.")
    parser.add_argument("--data", type=Path, help="JSON file containing curated graph nodes and relationships")
    args = parser.parse_args()

    driver = create_driver()
    try:
        driver.verify_connectivity()
        constraint_count = create_schema(driver)
        print(f"Neo4j connected; {constraint_count} identity constraints are ready.")
        if args.data:
            data = load_json(args.data)
            counts = populate_graph(driver, data.get("nodes", []), data.get("relationships", []))
            print(f"Loaded {counts['nodes_processed']} nodes and "
                  f"{counts['relationships_processed']} relationships.")
        else:
            print("No graph data loaded. Pass --data with curated, source-backed knowledge.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
