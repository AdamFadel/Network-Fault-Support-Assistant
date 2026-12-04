"""Student 4: semantic search over the ChromaDB collection."""
from VectorDB.vector_database import collection

def search_documents(query, top_k=3):

    """
    ChromaDB query parameters:
        query_texts: Pass text; ChromaDB generates embeddings automatically
        query_embeddings: Pass manually generated embeddings. (not used)
        n_results: Number of results to retrieve
    """
    # Prevents empty queries, whitespace-only queries, and non-string inputs
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    # Ensures that the number of requested results is a positive integer
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Avoids attempting a search against an empty database
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_documents = []

    for i, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        retrieved_documents.append({
            "text": document,
            "source": metadata["source"],
            "topic": metadata["topic"],
            "chunk_index": metadata["chunk_index"],
            "distance": distance
        })

    return retrieved_documents

if __name__ == "__main__":

    # Valid query
    results = search_documents(
        "What causes high network latency?"
    )

    print(f"Retrieved {len(results)} results")

    # Invalid queries
    test_queries = ["", "   ", None]

    for query in test_queries:
        try:
            search_documents(query)
        except ValueError as error:
            print(f"Validation passed: {error}")

    # Invalid top_k
    try:
        search_documents("What is DNS?", top_k=0)
    except ValueError as error:
        print(f"Validation passed: {error}")