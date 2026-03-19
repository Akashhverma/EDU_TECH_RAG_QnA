"""
Evaluation script for the Edutech QA system.
Tests retrieval accuracy and answer quality on the built-in dataset.
"""

import json
import time
from pathlib import Path

from config.settings import DATASET_PATH
from src.vector_store import load_vector_store
from src.logger import get_logger

log = get_logger(__name__)


def evaluate_retrieval(top_k: int = 4, sample_size: int | None = None) -> dict:
    """
    Evaluate retrieval quality: for each question in the dataset,
    check if the correct Q&A pair appears in the top-k results.

    Returns:
        dict with hit_rate, mrr, avg_time, and per-question details.
    """
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if sample_size:
        data = data[:sample_size]

    store = load_vector_store()
    hits = 0
    reciprocal_ranks = []
    details = []
    total_time = 0.0

    for item in data:
        q = item["question"]
        expected_id = item.get("id", -1)

        start = time.perf_counter()
        docs = store.similarity_search(q, k=top_k)
        elapsed = time.perf_counter() - start
        total_time += elapsed

        retrieved_ids = [d.metadata.get("id") for d in docs]
        hit = expected_id in retrieved_ids

        if hit:
            hits += 1
            rank = retrieved_ids.index(expected_id) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        details.append({
            "question": q,
            "expected_id": expected_id,
            "retrieved_ids": retrieved_ids,
            "hit": hit,
            "time_ms": round(elapsed * 1000, 2),
        })

    n = len(data)
    hit_rate = hits / n if n else 0
    mrr = sum(reciprocal_ranks) / n if n else 0
    avg_time = (total_time / n * 1000) if n else 0

    result = {
        "total_queries": n,
        "top_k": top_k,
        "hit_rate": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "avg_retrieval_ms": round(avg_time, 2),
        "details": details,
    }

    log.info(
        "Retrieval evaluation: hit_rate=%.2f%%, MRR=%.4f, avg_time=%.1fms",
        hit_rate * 100,
        mrr,
        avg_time,
    )
    return result


def save_eval_report(output_path: str = "data/eval_report.json"):
    """Run evaluation and save results to a JSON file."""
    result = evaluate_retrieval()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log.info("Evaluation report saved to %s", output_path)
    return result


if __name__ == "__main__":
    report = save_eval_report()
    print(f"\nRetrieval Evaluation Results:")
    print(f"  Total queries: {report['total_queries']}")
    print(f"  Top-K:         {report['top_k']}")
    print(f"  Hit Rate:      {report['hit_rate']*100:.1f}%")
    print(f"  MRR:           {report['mrr']:.4f}")
    print(f"  Avg Time:      {report['avg_retrieval_ms']:.1f} ms")
