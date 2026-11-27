# Network Fault Support Assistant

An agentic technical-support application with three independent tools:

- **Machine Learning** – classifies fault severity (0, 1, 2) using the Telstra Network Disruptions dataset
- **ChromaDB** – semantic retrieval over network troubleshooting documents
- **Neo4j** – knowledge-graph queries about devices, events, faults, causes, and procedures

LangGraph coordinates the tools and manages the agent workflow (maximum 5 iterations).

## Repository structure

| Folder | Owner | Purpose |
|---|---|---|
| `data/` | Student 1 | Raw and processed Telstra data (not committed) |
| `ML/` | Students 1 & 2 | Preprocessing, training, prediction |
| `VectorDB/` | Students 3 & 4 | Documents, chunking, embeddings, retrieval |
| `GraphDB/` | Student 5 | Neo4j schema, setup, queries |
| `Agent/` | Student 6 | LangGraph state, tools, workflow |
| `Interface/` | Student 7 | CLI / chat interface |
| `tests/` | Student 7 (+ module owners) | Unit and integration tests |
| `docs/` | Student 7 | Architecture diagram |
| `test_logs/` | Student 7 | Collected test logs |

## Agreed interfaces

| Module | Function | Result |
|---|---|---|
| ML | `predict_fault(features)` | Severity (0/1/2), optionally class probabilities |
| ChromaDB | `search_documents(query)` | Passages with source metadata and similarity |
| Neo4j | `query_network_graph(question)` | Nodes, relationships, query results |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in real values
```

Download the Telstra CSV files from Kaggle into `data/raw/`.

## Running

_TODO (Student 7): add run guide, indexing steps, graph setup steps, and test instructions._
