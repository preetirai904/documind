"""
DocuMind - Ingestion Pipeline
Loads PDF documents, splits them into overlapping chunks, generates
embeddings, and persists them to a local FAISS vector index.

Usage:
    python src/ingest.py --data_dir data/ --index_dir index/
"""
import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def load_documents(data_dir: str):
    """Load all PDFs from a directory into LangChain Document objects."""
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} pages from '{data_dir}'")
    return docs


def chunk_documents(docs, chunk_size: int = 1000, chunk_overlap: int = 150):
    """Split documents into overlapping chunks for better retrieval granularity."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def build_index(chunks, index_dir: str):
    """Embed chunks and persist a FAISS vector store to disk."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(index_dir)
    print(f"Saved FAISS index to '{index_dir}'")


def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into a FAISS vector index.")
    parser.add_argument("--data_dir", default="data", help="Folder containing source PDFs")
    parser.add_argument("--index_dir", default="index", help="Output folder for the FAISS index")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--chunk_overlap", type=int, default=150)
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set. Add it to a .env file (see .env.example).")

    docs = load_documents(args.data_dir)
    if not docs:
        raise SystemExit(f"No PDFs found in '{args.data_dir}'. Add some files and re-run.")

    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    build_index(chunks, args.index_dir)


if __name__ == "__main__":
    main()
