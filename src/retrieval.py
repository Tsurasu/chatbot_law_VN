"""
retrieval system combining embedding and vector store
"""

import os
import re
from typing import List, Dict, Optional, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from src.embedding import VNLawEmbedder
from src.vector_store import FAISSVectorStore


class RetrievalSystem:
    """retrieval system for semantic search"""
    
    def __init__(
        self,
        embedder: Optional[VNLawEmbedder] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        model_name: Optional[str] = None,
        model_cache_dir: Optional[str] = None
    ):
        """init retrieval system"""
        # init embedder
        if embedder is None:
            self.embedder = VNLawEmbedder(
                model_name=model_name,
                model_cache_dir=model_cache_dir
            )
        else:
            self.embedder = embedder
        
        # Initialize vector store
        if vector_store is None:
            self.vector_store = FAISSVectorStore(
                embedding_dim=self.embedder.get_embedding_dimension()
            )
        else:
            self.vector_store = vector_store
        
        # BM25 index (will be built when documents are added)
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_tokenized_docs: List[List[str]] = []
    
    def add_documents(
        self,
        documents: List[Dict[str, str]],
        batch_size: int = 32
    ):
        """
        Add documents to the vector store.
        
        Args:
            documents: List of dicts with 'id' and 'text' keys (and optionally other metadata)
            batch_size: Batch size for encoding
        """
        if not documents:
            return
        
        # Extract texts
        texts = [doc['text'] for doc in documents]
        
        # Create embeddings
        print(f"Creating embeddings for {len(texts)} documents...")
        embeddings = self.embedder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True
        )
        
        # Prepare metadata (preserve all fields from documents)
        metadata = []
        for doc in documents:
            metadata.append({
                'id': doc.get('id', ''),
                'text': doc.get('text', ''),
                'source': doc.get('source', ''),
                'chunk_index': doc.get('chunk_index', 0),
                'original_id': doc.get('original_id', doc.get('id', ''))
            })
        
        # Add to vector store
        self.vector_store.add_vectors(embeddings, metadata)
        
        # Build BM25 index
        self._build_bm25_index()
    
    def retrieve(
        self,
        query: str,
        k: int = 10,
        return_scores: bool = True,
        use_hybrid_search: bool = True,
        hybrid_weight: float = 0.6
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query using hybrid search (vector + BM25).
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            return_scores: Whether to include similarity scores in results
            use_hybrid_search: Whether to use hybrid search (vector + BM25)
            hybrid_weight: Weight for BM25 score (0.0 = only vector, 1.0 = only BM25, 0.5 = balanced)
            
        Returns:
            List of dictionaries with document information and optionally scores
        """
        # Retrieve more candidates for re-ranking
        retrieve_k = k * 3 if use_hybrid_search else k
        
        # Vector search
        query_embedding = self.embedder.encode(query, convert_to_numpy=True)
        distances, indices = self.vector_store.search(query_embedding, k=retrieve_k)
        
        # Format initial results
        results = []
        result_indices = set()
        for i, (score, idx) in enumerate(zip(distances[0], indices[0])):
            result = self._format_result(
                metadata_idx=idx,
                rank=i + 1,
                score=float(score),
                return_scores=return_scores
            )
            results.append(result)
            result_indices.add(idx)
        
        # Apply hybrid search (BM25 + vector) if enabled
        if use_hybrid_search:
            if self.bm25_index is None:
                print("Warning: BM25 index not available, using vector search only")
            else:
                print(f"Using hybrid search (BM25 weight: {hybrid_weight})")
                results = self._apply_hybrid_search(
                    query=query,
                    results=results,
                    result_indices=result_indices,
                    hybrid_weight=hybrid_weight
                )
                # Take top k after hybrid search
                results = results[:k]
                # Re-rank
                for i, result in enumerate(results):
                    result['rank'] = i + 1
        
        return results
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize Vietnamese text for BM25.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        # Simple tokenization: lowercase and split by word boundaries
        text_lower = text.lower()
        tokens = re.findall(r'\b\w+\b', text_lower)
        # Filter short tokens
        tokens = [t for t in tokens if len(t) > 1]
        return tokens
    
    def _build_bm25_index(self):
        """Build BM25 index from all documents in vector store."""
        if self.vector_store.get_size() == 0:
            print("Warning: Cannot build BM25 index - vector store is empty")
            return
        
        print(f"Building BM25 index from {self.vector_store.get_size()} documents...")
        
        # Tokenize all documents
        self.bm25_tokenized_docs = []
        for metadata in self.vector_store.metadata:
            text = metadata.get('text', '')
            tokens = self._tokenize(text)
            self.bm25_tokenized_docs.append(tokens)
        
        # Build BM25 index
        if self.bm25_tokenized_docs:
            self.bm25_index = BM25Okapi(self.bm25_tokenized_docs)
            print(f"Built BM25 index with {len(self.bm25_tokenized_docs)} documents")
        else:
            print("Warning: No tokenized documents for BM25 index")
    
    def _apply_hybrid_search(
        self,
        query: str,
        results: List[Dict],
        result_indices: set,
        hybrid_weight: float = 0.6
    ) -> List[Dict]:
        """
        Apply hybrid search combining vector similarity and BM25 scores.
        
        Args:
            query: Original query text
            results: List of result dictionaries from vector search
            result_indices: Set of indices from vector search
            hybrid_weight: Weight for BM25 (0.0 = only vector, 1.0 = only BM25, 0.5 = balanced)
            
        Returns:
            Re-ranked results with hybrid scores
        """
        if self.bm25_index is None:
            return results
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        if not query_tokens:
            print("Warning: No tokens extracted from query for BM25")
            return results
        
        print(f"BM25 query: '{query}' -> tokens: {query_tokens}")
        
        # Get BM25 scores for all documents
        bm25_scores = self.bm25_index.get_scores(query_tokens)
        
        # Normalize BM25 scores to 0-1 range (using min-max normalization)
        if len(bm25_scores) > 0:
            min_score = min(bm25_scores)
            max_score = max(bm25_scores)
            if max_score > min_score:
                bm25_scores_normalized = [(s - min_score) / (max_score - min_score) for s in bm25_scores]
            else:
                bm25_scores_normalized = [0.0] * len(bm25_scores)
        else:
            bm25_scores_normalized = [0.0] * len(bm25_scores)
        
        # Normalize vector scores to 0-1 range
        vector_scores = [r.get('score', 0.0) for r in results]
        print(f"Vector scores range: min={min(vector_scores) if vector_scores else 0}, max={max(vector_scores) if vector_scores else 0}")
        
        if vector_scores:
            min_vec = min(vector_scores)
            max_vec = max(vector_scores)
            if max_vec > min_vec:
                vector_scores_normalized = [(s - min_vec) / (max_vec - min_vec) for s in vector_scores]
            else:
                vector_scores_normalized = [1.0] * len(vector_scores)
        else:
            vector_scores_normalized = [0.0] * len(results)
        
        # Calculate hybrid scores
        for i, result in enumerate(results):
            # Find the index in metadata by matching id and text
            idx = None
            for j, metadata in enumerate(self.vector_store.metadata):
                if (metadata.get('id') == result['id'] and 
                    metadata.get('text') == result['text']):
                    idx = j
                    break
            
            if idx is not None and idx < len(bm25_scores_normalized):
                vector_score = vector_scores_normalized[i] if i < len(vector_scores_normalized) else 0.0
                bm25_score = bm25_scores_normalized[idx]
                
                # Hybrid score: weighted combination
                hybrid_score = (1 - hybrid_weight) * vector_score + hybrid_weight * bm25_score
                
                result['score'] = hybrid_score
                result['vector_score'] = vector_score
                result['bm25_score'] = bm25_score
            else:
                # If index not found, keep original score (vector only)
                result['vector_score'] = vector_scores_normalized[i] if i < len(vector_scores_normalized) else 0.0
                result['bm25_score'] = 0.0
                result['score'] = result['vector_score']
        
        # Also add top BM25 results that weren't in vector results
        if hybrid_weight > 0 and len(results) < len(self.vector_store.metadata):
            # Get top BM25 results (top 20)
            top_bm25_count = min(20, len(bm25_scores))
            top_bm25_indices = sorted(
                range(len(bm25_scores)),
                key=lambda i: bm25_scores[i],
                reverse=True
            )[:top_bm25_count]
            
            # Add BM25 results that aren't in vector results
            for bm25_idx in top_bm25_indices:
                if bm25_idx not in result_indices and bm25_idx < len(self.vector_store.metadata):
                    result = self._format_result(
                        metadata_idx=bm25_idx,
                        rank=0,
                        score=bm25_scores_normalized[bm25_idx],
                        return_scores=True
                    )
                    result['vector_score'] = 0.0
                    result['bm25_score'] = bm25_scores_normalized[bm25_idx]
                    result['score'] = hybrid_weight * bm25_scores_normalized[bm25_idx]
                    results.append(result)
        
        # Sort by hybrid score (descending)
        results.sort(key=lambda x: x.get('score', 0.0), reverse=True)
        
        # Debug: print top 5 results with scores
        print(f"Top 5 results after hybrid search:")
        for i, r in enumerate(results[:5], 1):
            print(f"  {i}. Score={r.get('score', 0):.4f} (vec={r.get('vector_score', 0):.4f}, bm25={r.get('bm25_score', 0):.4f}) - {r.get('text', '')[:80]}...")
        
        return results
    
    def _format_result(
        self,
        metadata_idx: int,
        rank: int,
        score: float,
        return_scores: bool = True
    ) -> Dict:
        """
        format result from metadata
        
        Args:
            metadata_idx: Index in metadata list
            rank: Rank of result
            score: Similarity score
            return_scores: Whether to include score
            
        Returns:
            Formatted result dictionary
        """
        metadata = self.vector_store.metadata[metadata_idx]
        result = {
            'rank': rank,
            'id': metadata.get('id', ''),
            'text': metadata.get('text', ''),
            'source': metadata.get('source', ''),
            'chunk_index': metadata.get('chunk_index', 0),
            'original_id': metadata.get('original_id', '')
        }
        if return_scores:
            result['score'] = float(score)
        return result
    
    def retrieve_batch(
        self,
        queries: List[str],
        k: int = 10,
        return_scores: bool = True
    ) -> List[List[Dict]]:
        """
        Retrieve documents for multiple queries.
        
        Args:
            queries: List of query texts
            k: Number of documents to retrieve per query
            return_scores: Whether to include similarity scores
            
        Returns:
            List of result lists, one per query
        """
        # Encode all queries
        query_embeddings = self.embedder.encode(queries)
        
        # Search for all queries
        distances, indices = self.vector_store.search(query_embeddings, k=k)
        
        # Process results
        all_results = []
        for query_idx in range(len(queries)):
            query_results = []
            for rank, (score, idx) in enumerate(zip(distances[query_idx], indices[query_idx])):
                result = self._format_result(
                    metadata_idx=idx,
                    rank=rank + 1,
                    score=score,
                    return_scores=return_scores
                )
                query_results.append(result)
            all_results.append(query_results)
        
        return all_results
    
    def save(self, directory: str):
        """
        Save retrieval system (vector store) to disk.
        
        Args:
            directory: Directory to save to
        """
        os.makedirs(directory, exist_ok=True)
        self.vector_store.save(directory)
    
    @classmethod
    def load(
        cls,
        directory: str,
        embedder: Optional[VNLawEmbedder] = None,
        model_name: Optional[str] = None,
        model_cache_dir: Optional[str] = None
    ) -> 'RetrievalSystem':
        """
        Load retrieval system from disk.
        
        Args:
            directory: Directory to load from
            embedder: VNLawEmbedder instance (will create if None)
            model_name: Model name for embedder (if creating new)
            model_cache_dir: Model cache directory (if creating new)
            
        Returns:
            RetrievalSystem instance
        """
        # Load or create embedder
        if embedder is None:
            embedder = VNLawEmbedder(
                model_name=model_name,
                model_cache_dir=model_cache_dir
            )
        
        # Load vector store
        vector_store = FAISSVectorStore.load(directory)
        
        # Create instance
        instance = cls(embedder=embedder, vector_store=vector_store)
        
        # Build BM25 index after loading
        instance._build_bm25_index()
        
        return instance
    
    def get_stats(self) -> Dict:
        """Get statistics about the retrieval system."""
        return {
            'num_documents': self.vector_store.get_size(),
            'embedding_dim': self.embedder.get_embedding_dimension(),
            'max_seq_length': self.embedder.get_max_seq_length()
        }

