
"""
HimSafar - Document Loader
Loads and splits raw text files for the in-memory RAG pipeline.
"""

import os

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_DIR = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "raw"
)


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
        raise ValueError("No source documents found in data/raw.")

    print(f"Loaded {len(documents)} source documents.")

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No document chunks generated.")

    print(f"Created {len(chunks)} chunks.")

    return chunks
