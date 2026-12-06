"""Student 4: chunking, embeddings, ChromaDB collection creation"""

from pathlib import Path
import re
import chromadb
from chromadb.utils import embedding_functions

# ============================================================
# Embedding Model Configuration
# ============================================================
# Model: all-MiniLM-L6-v2
# Library: Sentence Transformers
# Dimensions: 384
# Max Sequence Length: 256 tokens
# Runs locally without a paid API.
# Used to generate embeddings for document storage and semantic search.

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents" / "cleaned"
CHROMA_DIR = BASE_DIR / "chroma_data"


# ChromaDB configuration
COLLECTION_NAME = "network_troubleshooting"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500
# Chunk Overlap: 1 Sentence


embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
)


# creates a local ChromaDB database that remains saved between program executions.
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


# Create or retrieve collection
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function # Important part to automatically convert text to embeddings
)


# ============================================================
# Implementing Function
# ============================================================


def load_documents():
    documents = []
    for file_path in DOCUMENTS_DIR.rglob("*.txt"):
        content = file_path.read_text(encoding="utf-8").strip()

        if content:
            documents.append({
                "text": content,
                "source": file_path.name,
                "topic": file_path.parent.name
            })

    return documents


def split_text(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = ""
    last_sentence = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) + (1 if current_chunk else 0) <= CHUNK_SIZE:
            current_chunk += " " + sentence if current_chunk else sentence

        else:
            if current_chunk:
                chunks.append(current_chunk)

            current_chunk = (
                f"{last_sentence} {sentence}"
                if last_sentence
                else sentence
            )

        last_sentence = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def populate_collection():
    documents = load_documents()

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        chunks = split_text(document["text"])

        for index, chunk in enumerate(chunks):
            ids.append(f"{document['source']}_{index}")
            texts.append(chunk)
            metadatas.append({
                "source": document["source"],
                "topic": document["topic"],
                "chunk_index": index
            })
    if ids:
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )

    print(f"Stored {len(ids)} chunks in ChromaDB")

def reset_collection():
    """
    Resets the ChromaDB collection to prevent duplicate ID errors
    when inserting documents that already exist.
    """
    global collection

    client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

if __name__ == "__main__":
    print("\nStarting ChromaDB population...")

    documents = load_documents()
    print(f"Loaded documents: {len(documents)}")

    if not documents:
        print("ERROR: No cleaned TXT documents found.")
    else:
        populate_collection()

    print("\nDatabase verification:")
    print("Total chunks:", collection.count())

    sample = collection.peek(limit=2)
    print("Sample IDs:", sample["ids"])
    print("Sample metadata:", sample["metadatas"])