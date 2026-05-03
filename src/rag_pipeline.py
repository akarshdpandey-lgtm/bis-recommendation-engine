"""
Complete RAG Pipeline for BIS Standard Recommendations.

Uses a local LLM (or API) to generate rationale for recommended standards.
Falls back to template-based generation if no LLM is available.
"""

import json
import time
import os
import re
from typing import List, Dict, Optional
from src.retriever import BISRetriever
from src.embedder import BISEmbedder


class BISRAGPipeline:
    """
    End-to-end RAG pipeline:
    1. Query preprocessing
    2. Retrieval (FAISS + re-ranking)
    3. LLM-based rationale generation (or template fallback)
    4. Output formatting
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_llm: bool = False,
        llm_model: str = "google/flan-t5-small"
    ):
        print("Initializing BIS RAG Pipeline...")
        
        # Initialize embedder and retriever
        self.embedder = BISEmbedder(model_name=model_name)
        if not self.embedder.load_index():
            raise ValueError(
                "No FAISS index found. Run the data pipeline first:\n"
                "  python -c \"from src.pdf_parser import BISPDFParser; "
                "from src.chunker import BISChunker; "
                "from src.embedder import BISEmbedder; "
                "p = BISPDFParser(); stds = p.run(); "
                "c = BISChunker(); chunks = c.run(stds); "
                "e = BISEmbedder(); e.run(chunks)\""
            )
        
        self.retriever = BISRetriever(embedder=self.embedder)
        
        # LLM for rationale generation
        self.use_llm = use_llm
        self.llm = None
        self.tokenizer = None
        
        if use_llm:
            self._load_llm(llm_model)
        
        print("Pipeline ready!")
    
    def _load_llm(self, model_name: str):
        """Load a small LLM for rationale generation."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            from transformers.pipelines import pipeline
            
            print(f"Loading LLM: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.llm = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=self.tokenizer,
                max_new_tokens=200
            )
            print("LLM loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load LLM ({e}). Using template-based rationale.")
            self.llm = None
            self.use_llm = False
    
    def process_query(
        self,
        query: str,
        top_k: int = 5,
        include_rationale: bool = True
    ) -> Dict:
        """
        Process a single query through the RAG pipeline.
        
        Args:
            query: Product description
            top_k: Number of standards to recommend
            include_rationale: Whether to generate rationale text
            
        Returns:
            Dict with query, recommended standards, rationale, and metadata
        """
        start_time = time.time()
        
        # Step 1: Detect category
        category = self.retriever.detect_category(query)
        
        # Step 2: Retrieve relevant standards
        retrieved = self.retriever.retrieve(
            query, top_k=top_k, category_filter=category
        )
        
        # Step 3: Generate rationale
        if include_rationale:
            rationale = self._generate_rationale(query, retrieved)
        else:
            rationale = ""
        
        # Step 4: Format output
        end_time = time.time()
        latency = end_time - start_time
        
        # Extract just standard numbers for the output
        standard_numbers = [r['standard_number'] for r in retrieved]
        
        result = {
            'query': query,
            'detected_category': category,
            'retrieved_standards': standard_numbers,
            'standard_details': retrieved,
            'rationale': rationale,
            'latency_seconds': round(latency, 4),
            'num_results': len(retrieved)
        }
        
        return result
    
    def _generate_rationale(
        self, query: str, standards: List[Dict]
    ) -> str:
        """Generate a brief rationale for why these standards are relevant."""
        if self.use_llm and self.llm:
            return self._llm_rationale(query, standards)
        else:
            return self._template_rationale(query, standards)
    
    def _template_rationale(
        self, query: str, standards: List[Dict]
    ) -> str:
        """Template-based rationale generation (fast, no LLM needed)."""
        if not standards:
            return "No relevant standards found for this product description."
        
        parts = [
            f"Based on your product description: \"{query}\"\n",
            f"The following BIS standards are recommended:\n"
        ]
        
        for i, std in enumerate(standards, 1):
            std_num = std.get('standard_number', 'N/A')
            title = std.get('title', 'N/A')
            category = std.get('category', 'N/A')
            score = std.get('relevance_score', 0)
            description = std.get('description', '')[:200]
            
            parts.append(
                f"\n{i}. {std_num} - {title}\n"
                f"   Category: {category}\n"
                f"   Relevance: {score:.2%}\n"
                f"   Reason: This standard is relevant because it covers "
                f"specifications related to your product in the {category} "
                f"category. {description[:150]}..."
            )
        
        parts.append(
            "\n\nNote: Please verify these recommendations with the "
            "latest BIS catalog and consult with a compliance expert "
            "for your specific product requirements."
        )
        
        return '\n'.join(parts)
    
    def _llm_rationale(
        self, query: str, standards: List[Dict]
    ) -> str:
        """LLM-based rationale generation."""
        context = "\n".join([
            f"- {s['standard_number']}: {s['title']} ({s['category']})"
            for s in standards
        ])
        
        prompt = (
            f"A manufacturer described their product as: \"{query}\"\n\n"
            f"The following BIS standards were found relevant:\n{context}\n\n"
            f"Briefly explain why each standard is relevant to this product "
            f"and what aspects of the product they cover."
        )
        
        try:
            if self.llm is not None:
                output = self.llm(prompt)
                # Extract text from pipeline output
                if isinstance(output, list) and len(output) > 0:
                    result = output[0].get('generated_text', '')
                else:
                    result = str(output)
                return result
            else:
                return self._template_rationale(query, standards)
        except Exception as e:
            return self._template_rationale(query, standards)
    
    def batch_process(
        self, queries: List[Dict], top_k: int = 5
    ) -> List[Dict]:
        """
        Process multiple queries (for evaluation).
        
        Args:
            queries: List of dicts with 'id' and 'query' fields
            top_k: Number of standards per query
            
        Returns:
            List of result dicts
        """
        results = []
        
        for item in queries:
            query_id = item.get('id', '')
            query_text = item.get('query', '')
            
            result = self.process_query(query_text, top_k=top_k)
            
            # Format for eval script
            eval_result = {
                'id': query_id,
                'retrieved_standards': result['retrieved_standards'],
                'latency_seconds': result['latency_seconds']
            }
            
            results.append(eval_result)
        
        return results


class BISRAGPipelineSimple:
    """
    Simplified RAG pipeline that works without LLM.
    Uses only retrieval + template-based output.
    This is the recommended pipeline for the hackathon submission.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print("Initializing Simple BIS RAG Pipeline...")
        self.embedder = BISEmbedder(model_name=model_name)
        
        if not self.embedder.load_index():
            raise ValueError("No FAISS index found. Run setup first.")
        
        self.retriever = BISRetriever(embedder=self.embedder)
        print("Pipeline ready!")
    
    def process_query(self, query: str, top_k: int = 5) -> Dict:
        """Process a single query."""
        start_time = time.time()
        
        category = self.retriever.detect_category(query)
        retrieved = self.retriever.retrieve(
            query, top_k=top_k, category_filter=category
        )
        
        latency = time.time() - start_time
        
        return {
            'retrieved_standards': [r['standard_number'] for r in retrieved],
            'standard_details': retrieved,
            'latency_seconds': round(latency, 4)
        }
    
    def batch_process(self, queries: List[Dict], top_k: int = 5) -> List[Dict]:
        """Process multiple queries for evaluation."""
        results = []
        for item in queries:
            result = self.process_query(item.get('query', ''), top_k=top_k)
            results.append({
                'id': item.get('id', ''),
                'retrieved_standards': result['retrieved_standards'],
                'latency_seconds': result['latency_seconds']
            })
        return results


if __name__ == "__main__":
    # Test the pipeline
    pipeline = BISRAGPipeline(use_llm=False)
    
    test_queries = [
        "We manufacture 53 grade OPC cement for construction",
        "TMT steel bars for reinforced concrete structures",
        "Ready mixed concrete for high-rise buildings",
        "Burnt clay bricks for load bearing walls",
        "Plywood sheets for interior furniture"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        result = pipeline.process_query(query, top_k=3)
        
        print(f"Standards: {result['retrieved_standards']}")
        print(f"Latency: {result['latency_seconds']}s")
        print(f"\nRationale:\n{result['rationale']}")