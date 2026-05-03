"""
inference.py - Mandatory entry point for judges.

Usage:
    python inference.py --input hidden_private_dataset.json --output team_results.json
    
This script:
1. Reads input JSON with queries
2. Passes each query through the RAG pipeline  
3. Outputs results in the required JSON format
"""

import argparse
import json
import sys
import time
import os
import re

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def setup_pipeline():
    """Initialize the RAG pipeline."""
    try:
        from src.rag_pipeline import BISRAGPipelineSimple
        pipeline = BISRAGPipelineSimple()
        return pipeline
    except Exception as e:
        print(f"Error initializing pipeline: {e}")
        print("Attempting to build index from scratch...")
        
        # Try to build everything from scratch
        try:
            from src.pdf_parser import BISPDFParser
            from src.chunker import BISChunker
            from src.embedder import BISEmbedder
            from src.rag_pipeline import BISRAGPipelineSimple
            
            parser = BISPDFParser()
            standards = parser.run()
            
            chunker = BISChunker(strategy="enriched")
            chunks = chunker.run(standards)
            
            embedder = BISEmbedder()
            embedder.run(chunks)
            
            pipeline = BISRAGPipelineSimple()
            return pipeline
        except Exception as e2:
            print(f"Fatal error: {e2}")
            sys.exit(1)


def clean_standard(std):
    """Standard number clean karo"""
    if not std:
        return ""
    # If std is a dict with key 'standard_number', extract it
    if isinstance(std, dict):
        std = std.get('standard_number', '')
    # Sirf pehli line lo (poora text nahi)
    std = std.split('\n')[0]
    # Extra spaces hatao
    std = ' '.join(std.split())
    # IS number extract karo
    match = re.match(r'(IS\s*\d+(?:\s*\([^)]*\))?(?:\s*:\s*\d{4})?)', std, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return std.strip()


def main():
    parser = argparse.ArgumentParser(
        description='BIS Standards Recommendation Engine - Inference'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input JSON file with queries'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to output JSON file for results'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=5,
        help='Number of standards to retrieve per query (default: 5)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        sys.exit(1)
    
    # Load input queries
    print(f"Loading queries from: {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    # Handle both list format and dict format
    if isinstance(input_data, dict):
        queries = input_data.get('queries', input_data.get('data', [input_data]))
    elif isinstance(input_data, list):
        queries = input_data
    else:
        print("Error: Unexpected input format")
        sys.exit(1)
    
    print(f"Loaded {len(queries)} queries")
    
    # Initialize pipeline
    print("Initializing RAG pipeline...")
    pipeline = setup_pipeline()
    
    # Process queries
    print("Processing queries...")
    results = []
    
    for i, item in enumerate(queries):
        query_id = item.get('id', str(i))
        query_text = item.get('query', item.get('product_description', ''))
        
        if not query_text:
            print(f"  Warning: Empty query for id={query_id}")
            results.append({
                'id': query_id,
                'retrieved_standards': [],
                'latency_seconds': 0.0
            })
            continue
        
        start_time = time.time()
        
        try:
            result = pipeline.process_query(query_text, top_k=args.top_k)
            latency = time.time() - start_time
            
            results.append({
                'id': query_id,
                'retrieved_standards': result['retrieved_standards'],
                'latency_seconds': round(latency, 4)
            })
            
            print(f"  [{i+1}/{len(queries)}] id={query_id}: "
                  f"{len(result['retrieved_standards'])} standards, "
                  f"{latency:.2f}s")
            
        except Exception as e:
            print(f"  Error processing query {query_id}: {e}")
            results.append({
                'id': query_id,
                'retrieved_standards': [],
                'latency_seconds': 0.0
            })
    
    # Clean and deduplicate standard numbers in results before saving
    for r in results:
        final = r.get('retrieved_standards', [])
        standard_numbers = []
        seen = set()
        for entry in final:
            clean = clean_standard(entry)
            # Duplicates check karo (year removed for base comparison)
            base = re.sub(r'\s*:\s*\d{4}', '', clean)
            if clean and base not in seen:
                seen.add(base)
                standard_numbers.append(clean)
        r['retrieved_standards'] = standard_numbers

    # Save results
    print(f"\nSaving results to: {args.output}")
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    avg_latency = sum(r['latency_seconds'] for r in results) / max(len(results), 1)
    avg_standards = sum(len(r['retrieved_standards']) for r in results) / max(len(results), 1)
    
    print(f"\n{'='*60}")
    print(f"INFERENCE COMPLETE")
    print(f"{'='*60}")
    print(f"Total queries: {len(results)}")
    print(f"Avg standards per query: {avg_standards:.1f}")
    print(f"Avg latency: {avg_latency:.2f}s")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()