"""
Evaluation Metrics for Multi-Hop Statutory Retrieval (Recall@K, MRR@K, Full-Hop Coverage@K, Wilcoxon Test).
"""

import json
import argparse
import numpy as np
from scipy.stats import wilcoxon


def recall_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float:
    if not gold:
        return 0.0
    hits = len(set(retrieved[:k]) & set(gold))
    return hits / len(set(gold))


def mrr_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float:
    gold_set = set(gold)
    for idx, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in gold_set:
            return 1.0 / idx
    return 0.0


def full_hop_coverage_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float:
    return 1.0 if set(gold).issubset(set(retrieved[:k])) else 0.0


def run_significance_test(scores_a: list[float], scores_b: list[float]) -> dict:
    stat, p_val = wilcoxon(scores_a, scores_b)
    return {"W": float(stat), "p_value": float(p_val), "significant_at_0_05": bool(p_val < 0.05)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, required=True)
    args = parser.parse_args()
    with open(args.benchmark, "r", encoding="utf-8") as f:
        queries = json.load(f)
    print(f"Loaded {len(queries)} evaluation queries.")
