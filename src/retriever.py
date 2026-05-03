"""
Retriever module that combines vector search with optional re-ranking
and category-based filtering for better BIS standard retrieval.
"""

import json
import re
from typing import List, Dict, Tuple, Optional
from src.embedder import BISEmbedder


class BISRetriever:
    """
    Advanced retriever with:
    1. Dense retrieval (FAISS)
    2. Category-based boosting
    3. Keyword matching bonus
    4. Deduplication by standard number
    """
    
    def __init__(
        self,
        embedder: Optional[BISEmbedder] = None,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        if embedder:
            self.embedder = embedder
        else:
            self.embedder = BISEmbedder(model_name=model_name)
            if not self.embedder.load_index():
                raise ValueError(
                    "No index found. Run embedder.run() first to build the index."
                )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        Retrieve top-k relevant BIS standards for a query.
        
        Args:
            query: Product description or search query
            top_k: Number of standards to return
            category_filter: Optional category to filter results
            
        Returns:
            List of dicts with standard info and relevance scores
        """
        # Get raw results with extra candidates for re-ranking
        search_k = top_k * 4  # Fetch more for re-ranking
        raw_results = self.embedder.search(query, top_k=search_k)
        
        # Apply category boosting and keyword matching
        scored_results = []
        for chunk, base_score in raw_results:
            final_score = base_score
            
            # Category boost
            if category_filter:
                chunk_category = chunk.get('category', '').lower()
                if category_filter.lower() in chunk_category:
                    final_score *= 1.2  # 20% boost for matching category
            
            # Keyword matching bonus
            keyword_bonus = self._keyword_match_score(query, chunk)
            final_score += keyword_bonus * 0.1
            
            scored_results.append((chunk, final_score))
        
        # Sort by final score
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        # Deduplicate by standard number
        seen_standards = set()
        final_results = []
        
        for chunk, score in scored_results:
            std_num = self._normalize_standard_number(
                chunk.get('standard_number', '')
            )
            
            if std_num and std_num not in seen_standards:
                seen_standards.add(std_num)
                final_results.append({
                    'standard_number': chunk.get('standard_number', ''),
                    'title': chunk.get('title', ''),
                    'category': chunk.get('category', ''),
                    'description': chunk.get('original_description',
                                            chunk.get('text', ''))[:500],
                    'relevance_score': round(score, 4),
                    'keywords': chunk.get('keywords', [])
                })
                
                if len(final_results) >= top_k:
                    break
        
        return final_results
    
    def _keyword_match_score(self, query: str, chunk: Dict) -> float:
        """Calculate keyword overlap score between query and chunk."""
        query_words = set(query.lower().split())
        chunk_keywords = set(
            kw.lower() for kw in chunk.get('keywords', [])
        )
        
        # Also check title words
        title_words = set(chunk.get('title', '').lower().split())
        chunk_words = chunk_keywords | title_words
        
        if not chunk_words:
            return 0.0
        
        overlap = query_words & chunk_words
        return len(overlap) / max(len(query_words), 1)
    
    def _normalize_standard_number(self, std_num: str) -> str:
        """Normalize standard number for deduplication."""
        # Extract just the IS number (e.g., "IS 269" from "IS 269 : 2015")
        match = re.match(r'(IS\s+\d+)', std_num)
        return match.group(1).strip() if match else std_num.strip()
    
    def detect_category(self, query: str) -> Optional[str]:
        """Auto-detect the most likely category from the query."""
        query_lower = query.lower()
        
        category_keywords = {
            'Cement': ['cement', 'portland', 'opc', 'ppc', 'pozzolana',
                      'clinker', 'slag cement', 'binding material'],
            'Steel': ['steel', 'reinforcement', 'rebar', 'tmt', 'rod',
                     'bar', 'structural', 'wire', 'mild steel'],
            'Concrete': ['concrete', 'rmc', 'ready mix', 'admixture',
                        'precast', 'prestressed'],
            'Aggregates': ['aggregate', 'sand', 'gravel', 'stone',
                          'crushed', 'coarse', 'fine aggregate'],
            'Bricks': ['brick', 'block', 'masonry', 'fly ash brick',
                      'clay brick'],
            'Timber': ['timber', 'wood', 'plywood', 'lumber'],
            'Tiles': ['tile', 'ceramic', 'vitrified', 'flooring'],
            'Pipes': ['pipe', 'drainage', 'sewage', 'plumbing'],
        }
        
        best_category = None
        best_score = 0
        
        for category, keywords in category_keywords.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            if score > best_score:
                best_score = score
                best_category = category
        
        return best_category if best_score > 0 else None


if __name__ == "__main__":
    retriever = BISRetriever()
    
    test_queries = [
        "I manufacture OPC cement for building construction",
        "TMT steel bars for reinforced concrete",
        "Ready mix concrete for residential buildings",
        "Clay bricks for wall construction",
        "Fine aggregate sand for plastering"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 60)
        
        category = retriever.detect_category(query)
        results = retriever.retrieve(query, top_k=3,
                                     category_filter=category)
        
        for i, result in enumerate(results, 1):
            print(f"  {i}. [{result['relevance_score']:.4f}] "
                  f"{result['standard_number']}: {result['title'][:80]}")