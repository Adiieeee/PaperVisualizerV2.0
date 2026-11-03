import chromadb
from chromadb.config import Settings
import os
from typing import List, Dict

class ChromaStore:
    def __init__(self, persist_directory: str = "data/processed/chroma_db"):
        os.makedirs(persist_directory, exist_ok=True)
        # Initialize local persistent Chroma client. Anonymous telemetry is ON by default in chromadb;
        # this is a local, privacy-sensitive tool, so it is turned off (does not touch stored data).
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        
        # Two collections as per spec
        self.chunks_collection = self.client.get_or_create_collection(name="chunks")
        self.community_collection = self.client.get_or_create_collection(name="community_summaries")

    def add_chunks(self, chunks: List[Dict[str, str]], embeddings: List[List[float]]):
        """
        Add raw document chunks to ChromaDB.
        """
        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [{"doc_id": chunk["doc_id"]} for chunk in chunks]
        
        self.chunks_collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        print(f"Upserted {len(ids)} chunks to ChromaDB.")

    def add_community_summaries(self, summaries: List[Dict[str, str]], embeddings: List[List[float]]):
        """
        Replace ALL community summaries in ChromaDB with these.
        summaries is a list of dicts: {"community_id": "...", "summary": "..."}
        Ids are 0..N-1 per build, so an upsert alone would leave a previous build's higher ids
        behind. Only this build-derived collection is cleared, never `chunks`.
        """
        old_ids = self.community_collection.get(include=[])["ids"]
        if old_ids:
            self.community_collection.delete(ids=old_ids)
        if not summaries:
            print("No community summaries to store (collection cleared).")
            return
        ids = [str(s["community_id"]) for s in summaries]
        documents = [s["summary"] for s in summaries]
        
        self.community_collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents
        )
        print(f"Upserted {len(ids)} community summaries to ChromaDB.")

    def search_chunks(self, query_embedding: List[float], n_results: int = 5, doc_ids: List[str] = None):
        """
        Search for most relevant chunks, optionally only in the given documents (PDF file names).
        """
        kwargs = {"where": {"doc_id": {"$in": list(doc_ids)}}} if doc_ids else {}
        results = self.chunks_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            **kwargs
        )
        return results

    def search_communities(self, query_embedding: List[float], n_results: int = 3):
        """
        Search for most relevant community summaries.
        """
        results = self.community_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results
