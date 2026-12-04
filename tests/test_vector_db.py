"""Unit tests for the ChromaDB module"""
import pytest
from VectorDB import document_retriever

class MockCollection:
    def __init__(self, count=3):
        self.total_count = count
        self.query_arguments = None

    def count(self):
        return self.total_count

    def query(self, **kwargs):
        self.query_arguments = kwargs

        return {
            "documents": [
                ["Network latency causes delays.",
                 "Packet loss occurs when packets fail to arrive.",
                 "DNS translates domain names into IP addresses."]
            ],
            "metadatas": [
                [
                    {
                        "source": "latency.txt",
                        "topic": "latency",
                        "chunk_index": 0
                    },
                    {
                        "source": "packet_loss.txt",
                        "topic": "packet_loss",
                        "chunk_index": 1
                    },
                    {
                        "source": "dns.txt",
                        "topic": "DNS",
                        "chunk_index": 2
                    }
                ]
            ],
            "distances": [[0.15, 0.25, 0.35]]
        }


@pytest.fixture
def mock_collection(monkeypatch):
    collection = MockCollection()

    monkeypatch.setattr(
        document_retriever,
        "collection",
        collection
    )

    return collection


def test_search_documents_valid_query(mock_collection):
    results = document_retriever.search_documents(
        "What causes network latency?"
    )

    assert len(results) == 3
    assert results[0]["source"] == "latency.txt"
    assert results[0]["topic"] == "latency"


def test_search_documents_empty_query():
    with pytest.raises(ValueError):
        document_retriever.search_documents("")


def test_search_documents_whitespace_query():
    with pytest.raises(ValueError):
        document_retriever.search_documents("   ")


def test_search_documents_invalid_query_type():
    with pytest.raises(ValueError):
        document_retriever.search_documents(None)


def test_search_documents_invalid_top_k():
    with pytest.raises(ValueError):
        document_retriever.search_documents(
            "What is DNS?",
            top_k=0
        )


def test_search_documents_negative_top_k():
    with pytest.raises(ValueError):
        document_retriever.search_documents(
            "What is DNS?",
            top_k=-1
        )


def test_search_documents_exceeds_collection_size(mock_collection):
    mock_collection.total_count = 2

    document_retriever.search_documents(
        "What is DNS?",
        top_k=10
    )

    assert mock_collection.query_arguments["n_results"] == 2


def test_search_documents_result_structure(mock_collection):
    results = document_retriever.search_documents(
        "What is network latency?"
    )

    expected_fields = {
        "text",
        "source",
        "topic",
        "chunk_index",
        "distance"
    }

    assert set(results[0].keys()) == expected_fields


def test_search_documents_empty_collection(mock_collection):
    mock_collection.total_count = 0

    results = document_retriever.search_documents(
        "What is DNS?"
    )

    assert results == []
