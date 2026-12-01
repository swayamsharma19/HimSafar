
"""
HimSafar - ChromaDB Index Builder
Builds the vector database automatically if it does not exist.
"""

import os
import shutil

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# CONFIGURATION

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_DIR = os.path.join(
    BASE_DIR, "..", "data", "raw"
)

PERSIST_DIR = os.path.join(
    BASE_DIR, "..", "data", "processed", "chroma_db"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# LOAD DOCUMENTS

def load_documents():

    if not os.path.exists(RAW_DATA_DIR):
        raise FileNotFoundError(
            f"Raw data directory not found: {RAW_DATA_DIR}"
        )

    loader = DirectoryLoader(
        RAW_DATA_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No source documents found.")

    print(f"Loaded {len(documents)} source documents.")

    return documents


# SPLIT DOCUMENTS

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks generated.")

    print(f"Created {len(chunks)} chunks.")

    return chunks


# BUILD VECTOR STORE

def build_vector_store(chunks):

    if not chunks:
        raise ValueError("Cannot build an empty vector store.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
        print("Removed previous ChromaDB index.")

    os.makedirs(
        os.path.dirname(PERSIST_DIR),
        exist_ok=True
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )

    print(f"ChromaDB created at: {PERSIST_DIR}")
    print(f"Indexed chunks: {len(chunks)}")

    return vector_store


# AUTOMATIC INDEX INITIALIZATION

def ensure_vector_store():

    database_file = os.path.join(
        PERSIST_DIR, "chroma.sqlite3"
    )

    if os.path.isfile(database_file):
        print("Existing ChromaDB index found.")
        return

    print("ChromaDB index missing. Building automatically...")

    documents = load_documents()
    chunks = split_documents(documents)

    build_vector_store(chunks)

    print("Automatic ChromaDB initialization completed.")


# MANUAL EXECUTION

if __name__ == "__main__":

    documents = load_documents()
    chunks = split_documents(documents)
    build_vector_store(chunks)

    print("ChromaDB index successfully created.")
