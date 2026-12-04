# Vector Database (ChromaDB)

This directory contains the document collection and vector database components of the **Network Fault Support Assistant** project.

The system uses ChromaDB to store document embeddings and perform semantic search over network troubleshooting documentation.

## Overview

The VectorDB component consists of two main stages:

1. **Document Collection and Processing:** Collects PDF documents, extracts their text, and cleans the extracted content.
2. **Vector Database and Semantic Search:** Converts cleaned text into embeddings, stores them in ChromaDB, and retrieves relevant information based on user queries.

## Directory Structure

```
VectorDB/
├── README.md
│
├── documents/
│   ├── raw/
│   │   └── .gitkeep
│   │
│   ├── cleaned/
│   │   └── .gitkeep
│   │
│   └── sources.csv
│
├── document_collection.py
├── vector_database.py
├── document_retriever.py
│
└── chroma_data/
    └── .gitkeep
```

## Document Collection and Processing

### Raw Documents

The `<span>documents/raw/</span>` directory contains the original PDF documents used as the knowledge source.

The collected documents cover networking topics such as:

* Routers
* Packet Loss
* Switches
* Connectivity
* Latency
* DNS

The `<span>sources.csv</span>` file records information about the collected documents and their sources.

### Cleaned Documents

The `<span>documents/cleaned/</span>` directory stores the extracted and cleaned text files generated from the original PDFs.

These files are generated automatically by `<span>document_collection.py</span>`.

To process the documents, run the following command from the project root:

```
python VectorDB/document_collection.py
```

The script extracts text from the PDFs, cleans the content, and saves the resulting text files in the cleaned directory.

## Vector Database

The `<span>vector_database.py</span>` module handles ChromaDB initialization and document storage.

Its responsibilities include:

* Loading cleaned text documents.
* Splitting documents into manageable chunks.
* Generating vector embeddings.
* Storing embeddings and metadata in ChromaDB.
* Persisting the vector database locally.

The `<span>chroma_data/</span>` directory contains the generated ChromaDB storage files.

## Semantic Search

The `<span>document_retriever.py</span>` module handles semantic retrieval.

Its responsibilities include:

* Receiving a text query.
* Converting the query into an embedding.
* Searching for semantically similar document chunks.
* Returning relevant passages and their associated metadata.

The retrieved information will be used by the LangGraph agent to support network troubleshooting responses.

## Workflow

The document retrieval pipeline follows these steps:

1. Collect original PDF documents.
2. Extract and clean their text.
3. Split the cleaned text into chunks.
4. Generate embeddings for the chunks.
5. Store the embeddings in ChromaDB.
6. Receive a user query.
7. Retrieve the most relevant document chunks.
8. Return the retrieved information to the agent.

## Dependencies

The VectorDB component requires the following Python packages:

* `<span>pypdf</span>` — PDF text extraction.
* `<span>chromadb</span>` — Vector database storage and retrieval.
* An embedding model or embedding provider for generating vector representations.

Install the project dependencies from the project root:

```
pip install -r requirements.txt
```

## Important Notes

* Original PDF documents should remain unchanged.
* Cleaned text files are generated automatically and do not need to be committed.
* ChromaDB storage files are generated locally and should not be committed.
* The original documents and their source information should be preserved.
* The document collection and retrieval scripts should be reproducible across team members.

## Team Responsibilities


| Student   | Responsibility                                                             |
| --------- | -------------------------------------------------------------------------- |
| Student 3 | Document collection, PDF extraction, and text cleaning                     |
| Student 4 | ChromaDB initialization, embeddings, document storage, and semantic search |
