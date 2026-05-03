"""
Embedding and Vector Store Management for BIS Standards.
Uses sentence-transformers for embeddings and FAISS for vector storage.
"""

import json
import os
import pickle
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class BISEmbedder:
    """
    Manages embeddings and FAISS vector store for BIS standards chunks.
    
    Uses all-MiniLM-L6-v2 (fast, good quality) or 
    all-mpnet-base-v2 (better quality, slightly slower).
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        index_path: str = "data/processed/faiss_index",
        chunks_path: str = "data/processed/chunks_with_embeddings.pkl"
    ):
        self.model_name = model_name
        self.index_path = index_path
        self.chunks_path = chunks_path
        
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        self.index = None
        self.chunks = []
    
    def embed_chunks(self, chunks: List[Dict], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for all chunks."""
        texts = [chunk['text'] for chunk in chunks]
        
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        
        return embeddings
    
    def build_index(self, chunks: List[Dict]) -> faiss.Index:
        """Build FAISS index from chunks."""
        embeddings = self.embed_chunks(chunks)
        
        # Use IndexFlatIP for cosine similarity (since embeddings are normalized)
        # This gives exact search results
        self.index = faiss.IndexFlatIP(self.dimension)
        embeddings_float32 = embeddings.astype('float32')
        self.index.add(embeddings_float32)  # type: ignore
        
        self.chunks = chunks
        
        print(f"FAISS index built with {self.index.ntotal} vectors")
        return self.index
    
    def save_index(self):
        """Save FAISS index and chunks to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, self.index_path)
        print(f"FAISS index saved to {self.index_path}")
        
        # Save chunks mapping
        with open(self.chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        print(f"Chunks saved to {self.chunks_path}")
    
    def load_index(self) -> bool:
        """Load FAISS index and chunks from disk."""
        if os.path.exists(self.index_path) and os.path.exists(self.chunks_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.chunks_path, 'rb') as f:
                self.chunks = pickle.load(f)
            print(f"Loaded index with {self.index.ntotal} vectors")
            return True
        return False
    
    def search(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[Dict, float]]:
        """
        Search for most relevant chunks given a query.
        Returns list of (chunk, score) tuples.
        """
        if self.index is None:
            raise ValueError("Index not built or loaded. Call build_index() or load_index() first.")
        
        # Embed query
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, top_k)  # type: ignore
        
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(distance)))
        
        return results
    
    def search_with_dedup(
        self, query: str, top_k: int = 5, search_k: int = 20
    ) -> List[Tuple[Dict, float]]:
        """
        Search with deduplication - ensures unique standards in results.
        Fetches more results and deduplicates by standard number.
        """
        raw_results = self.search(query, top_k=search_k)
        
        seen_standards = set()
        deduped_results = []
        
        for chunk, score in raw_results:
            std_num = chunk.get('standard_number', '')
            if std_num not in seen_standards:
                seen_standards.add(std_num)
                deduped_results.append((chunk, score))
                
                if len(deduped_results) >= top_k:
                    break
        
        return deduped_results
    
    def run(self, chunks: List[Dict]):
        """Complete embedding pipeline."""
        print("=" * 60)
        print("BIS Embedder - Building Vector Index")
        print("=" * 60)
        
        self.build_index(chunks)
        self.save_index()
        
        # Quick test
        test_query = "cement for building construction"
        results = self.search_with_dedup(test_query, top_k=3)
        
        print(f"\nTest query: '{test_query}'")
        for chunk, score in results:
            print(f"  [{score:.4f}] {chunk.get('standard_number', 'N/A')}: "
                  f"{chunk.get('title', 'N/A')[:80]}")
        
        print("=" * 60)


if __name__ == "__main__":
    # Load chunks
    with open("data/processed/chunks.json", 'r') as f:
        chunks = json.load(f)
    
    embedder = BISEmbedder()
    embedder.run(chunks)