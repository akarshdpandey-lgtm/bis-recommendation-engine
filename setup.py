"""
One-click setup script to build the entire pipeline.
Run: python setup.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("=" * 60)
    print("BIS Standards Recommendation Engine - Setup")
    print("=" * 60)
    
    # Step 1: Parse PDFs
    print("\n[1/3] Parsing BIS SP 21 PDFs...")
    from src.pdf_parser import BISPDFParser
    parser = BISPDFParser()
    standards = parser.run()
    
    if not standards:
        print("ERROR: No standards extracted from PDFs.")
        print("Make sure BIS SP 21 PDFs are in the data/raw/ directory.")
        sys.exit(1)
    
    # Step 2: Chunk standards
    print("\n[2/3] Chunking standards...")
    from src.chunker import BISChunker
    chunker = BISChunker(strategy="enriched")
    chunks = chunker.run(standards)
    
    # Step 3: Build embeddings and FAISS index
    print("\n[3/3] Building embeddings and FAISS index...")
    from src.embedder import BISEmbedder
    embedder = BISEmbedder()
    embedder.run(chunks)
    
    # Test
    print("\n" + "=" * 60)
    print("SETUP COMPLETE! Running test query...")
    print("=" * 60)
    
    from src.rag_pipeline import BISRAGPipeline
    pipeline = BISRAGPipeline(use_llm=False)
    
    result = pipeline.process_query(
        "OPC cement 53 grade for construction", top_k=3
    )
    
    print(f"\nTest Query: 'OPC cement 53 grade for construction'")
    print(f"Results: {result['retrieved_standards']}")
    print(f"Latency: {result['latency_seconds']}s")
    
    print("\n✅ Pipeline is ready!")
    print("Run: python inference.py --input <input.json> --output <output.json>")
    print("Or:  streamlit run src/app.py")


if __name__ == "__main__":
    main()