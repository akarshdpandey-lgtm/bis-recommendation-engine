"""
eval_script.py - Evaluation Script for BIS Standards Recommendation Engine

Calculates:
- Hit Rate @3: % of queries where at least 1 expected standard in top-3
- MRR @5: Mean Reciprocal Rank of first correct standard in top-5
- Average Latency: Average response time per query

Usage:
    python eval_script.py --predictions team_results.json --ground_truth ground_truth.json
"""

import json
import argparse
import sys
import re
from typing import Dict, List, Any


def normalize_standard(std: str) -> str:
    """Normalize standard number for comparison."""
    # Remove extra spaces, colons, and year suffixes for flexible matching
    std = std.strip().upper()
    # Extract just "IS XXXX" part
    match = re.match(r'(IS\s*\d+)', std)
    if match:
        return re.sub(r'\s+', ' ', match.group(1))
    return re.sub(r'\s+', ' ', std)


def calculate_hit_rate_at_k(
    predictions: list, ground_truth: dict, k: int = 3
) -> float:
    """
    Calculate Hit Rate @k.
    % of queries where at least 1 expected standard appears in top-k results.
    """
    if not predictions:
        return 0.0
    
    hits = 0
    total = 0
    
    for pred in predictions:
        pred_id = str(pred.get('id', ''))
        
        if pred_id not in ground_truth:
            continue
        
        total += 1
        expected = set(
            normalize_standard(s)
            for s in ground_truth[pred_id]
        )
        retrieved = [
            normalize_standard(s)
            for s in pred.get('retrieved_standards', [])[:k]
        ]
        
        # Check if any expected standard is in top-k
        if any(r in expected for r in retrieved):
            hits += 1
    
    return (hits / total * 100) if total > 0 else 0.0


def calculate_mrr_at_k(
    predictions: list, ground_truth: dict, k: int = 5
) -> float:
    """
    Calculate Mean Reciprocal Rank @k.
    Average of 1/rank of first correct standard in top-k.
    """
    if not predictions:
        return 0.0
    
    reciprocal_ranks = []
    
    for pred in predictions:
        pred_id = str(pred.get('id', ''))
        
        if pred_id not in ground_truth:
            continue
        
        expected = set(
            normalize_standard(s)
            for s in ground_truth[pred_id]
        )
        retrieved = [
            normalize_standard(s)
            for s in pred.get('retrieved_standards', [])[:k]
        ]
        
        # Find rank of first correct result
        rr = 0.0
        for rank, std in enumerate(retrieved, 1):
            if std in expected:
                rr = 1.0 / rank
                break
        
        reciprocal_ranks.append(rr)
    
    return (
        sum(reciprocal_ranks) / len(reciprocal_ranks)
        if reciprocal_ranks else 0.0
    )


def calculate_avg_latency(predictions: list) -> float:
    """Calculate average latency across all queries."""
    latencies = [
        p.get('latency_seconds', 0) for p in predictions
    ]
    return (
        sum(latencies) / len(latencies) if latencies else 0.0
    )


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate BIS Standard Recommendations'
    )
    parser.add_argument(
        '--predictions',
        type=str,
        required=True,
        help='Path to predictions JSON'
    )
    parser.add_argument(
        '--ground_truth',
        type=str,
        required=True,
        help='Path to ground truth JSON'
    )
    
    args = parser.parse_args()
    
    # Load files
    with open(args.predictions, 'r') as f:
        predictions = json.load(f)
    
    with open(args.ground_truth, 'r') as f:
        gt_data = json.load(f)
    
    # Build ground truth dict: id -> list of expected standards
    ground_truth: Dict[str, List[str]] = {}
    if isinstance(gt_data, list):
        for item in gt_data:
            item_id = str(item.get('id', ''))
            expected = item.get('expected_standards',
                               item.get('relevant_standards',
                                        item.get('standards', [])))
            ground_truth[item_id] = expected
    elif isinstance(gt_data, dict):
        ground_truth = gt_data
    
    # Calculate metrics
    hit_rate = calculate_hit_rate_at_k(predictions, ground_truth, k=3)
    mrr = calculate_mrr_at_k(predictions, ground_truth, k=5)
    avg_latency = calculate_avg_latency(predictions)
    
    # Print results
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Hit Rate @3:    {hit_rate:.2f}%  (Target: >80%)")
    print(f"MRR @5:         {mrr:.4f}   (Target: >0.7)")
    print(f"Avg Latency:    {avg_latency:.2f}s  (Target: <5s)")
    print("=" * 60)
    
    # Status check
    print("\nStatus:")
    print(f"  Hit Rate @3:  {'✅ PASS' if hit_rate > 80 else '❌ BELOW TARGET'}")
    print(f"  MRR @5:       {'✅ PASS' if mrr > 0.7 else '❌ BELOW TARGET'}")
    print(f"  Avg Latency:  {'✅ PASS' if avg_latency < 5 else '❌ ABOVE TARGET'}")
    
    # Save results
    eval_results = {
        'hit_rate_at_3': round(hit_rate, 2),
        'mrr_at_5': round(mrr, 4),
        'avg_latency_seconds': round(avg_latency, 2),
        'num_queries_evaluated': len(predictions)
    }
    
    with open('data/results/eval_results.json', 'w') as f:
        json.dump(eval_results, f, indent=2)


if __name__ == "__main__":
    main()