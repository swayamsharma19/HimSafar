
"""
build_index.py
----------------
Step 1 of the RAG pipeline: load raw text documents, split them into chunks,
embed them, and store them in a local ChromaDB vector database.

Run this ONCE (or whenever you add new source documents) to rebuild the index.
"""

import os
import shutil

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

RAW_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw"
)

PERSIST_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "processed",
    "chroma_db"
)

# MUST MATCH rag_chain.py
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------------------
# LOAD DOCUMENTS
# -----------------------------------------

def load_documents():
    """Load all .txt files from the raw data directory."""

    if not os.path.exists(RAW_DATA_DIR):
        raise FileNotFoundError(
            f"Raw data directory does not exist: {RAW_DATA_DIR}"
        )

    loader = DirectoryLoader(
        RAW_DATA_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if not documents:
        raise ValueError(
            "No .txt documents found in the raw data directory."
        )

    print(f"Loaded {len(documents)} source documents.")

    return documents


# -----------------------------------------
# SPLIT DOCUMENTS
# -----------------------------------------

def split_documents(documents):
    """
    Split documents into overlapping chunks.

    Chunk size = 500
    Chunk overlap = 100
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(
            "Document splitting produced no chunks."
        )

    print(f"Split into {len(chunks)} chunks.")

    return chunks


# -----------------------------------------
# BUILD VECTOR STORE
# -----------------------------------------

def build_vector_store(chunks):
    """Embed chunks and persist them to a local Chroma vector database."""

    if not chunks:
        raise ValueError(
            "Cannot build vector store with empty chunks."
        )

    # Use the SAME embedding model as rag_chain.py.

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Remove previous index before rebuilding.

    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
        print("Removed previous ChromaDB index.")

    os.makedirs(
        os.path.dirname(PERSIST_DIR),
        exist_ok=True
    )

    # Use Chroma's default collection.
    # rag_chain.py must also use the default collection.

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )

    print(
        f"Vector store built and persisted to: {PERSIST_DIR}"
    )

    print(
        f"Total indexed chunks: {len(chunks)}"
    )

    return vector_store


# -----------------------------------------
# MAIN EXECUTION
# -----------------------------------------

if __name__ == "__main__":

    docs = load_documents()

    chunks = split_documents(docs)

    build_vector_store(chunks)

    print(
        "\nDone! ChromaDB index successfully created."
    )

    print(
        "Now run: py -m streamlit run src/app.py"
    )
