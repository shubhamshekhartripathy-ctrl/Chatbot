import os
import json
import tempfile
from typing import Any, Dict, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
import chromadb

from llm import embeddings

CHROMA_PATH = "./chroma_db"
METADATA_FILE = "./document_metadata.json"

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

def load_metadata():
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, "r") as f:
            return json.load(f)
    return {}

def save_metadata(meta):
    with open(METADATA_FILE, "w") as f:
        json.dump(meta, f)

_THREAD_METADATA: Dict[str, dict] = load_metadata()

def _get_retriever(thread_id: Optional[str]):
    if thread_id and thread_id in _THREAD_METADATA:
        collection_name = f"thread_{thread_id}"
        try:
            # Check if collection exists
            chroma_client.get_collection(collection_name)
            vector_store = Chroma(
                client=chroma_client,
                collection_name=collection_name,
                embedding_function=embeddings
            )
            return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        except Exception:
            pass
    return None

def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        collection_name = f"thread_{thread_id}"
        try:
            chroma_client.delete_collection(collection_name)
        except Exception:
            pass

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            client=chroma_client,
            collection_name=collection_name
        )

        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
        save_metadata(_THREAD_METADATA)

        return _THREAD_METADATA[str(thread_id)]
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_METADATA

def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})
