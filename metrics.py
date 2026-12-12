import numpy as np
import polars as pl


def recall_at_k(candidates: list[int], relevant: set[int], k: int = 100) -> float:
    if k is None or k < 1:
        raise ValueError("k must be > 0")
    if not relevant:
        return 0.0

    top_k = np.asarray(candidates[:k])
    if top_k.size == 0:
        return 0.0

    rel_arr = np.fromiter(relevant, dtype=top_k.dtype, count=len(relevant))

    hits = np.count_nonzero(np.isin(top_k, rel_arr))

    return float(hits / len(relevant))


def ndcg_at_k(ranked_items: list[int], relevant: set[int], k: int = 10) -> float:
    if k is None or k < 1:
        raise ValueError("k must be > 0")
    
    if not relevant:
        return 0.0

    top_k = ranked_items[:k]
    if not top_k:
        return 0.0
        
    gains = np.fromiter((1.0 if item in relevant else 0.0 for item in top_k), dtype=np.float64, count=len(top_k))
    discounts = np.log2(np.arange(2, len(top_k) + 2))
    dcg = np.sum(gains / discounts)

    ideal_len = min(len(relevant), k)
    ideal_discounts = np.log2(np.arange(2, ideal_len + 2))
    idcg = np.sum(1.0 / ideal_discounts)

    return float(dcg / idcg)



def evaluate(evaluation: pl.DataFrame) -> dict[str, float]:
    """Average over requests with targets, counting missing predictions as zero."""
    recall_scores = []
    ndcg_scores = []

    for row in evaluation.iter_rows(named=True):
        relevant = set(row["relevant"] or [])
        if not relevant:
            continue
        predictions = row["predictions"] or []
        recall_scores.append(recall_at_k(predictions, relevant, k=100))
        ndcg_scores.append(ndcg_at_k(predictions, relevant, k=10))

    if not recall_scores:
        raise ValueError("No requests with relevant items to evaluate")

    return {
        "Recall@100": float(np.mean(recall_scores)),
        "NDCG@10": float(np.mean(ndcg_scores)),
    }


def main():
    array = [20, 40, 10]
    relevant = {20, 40}

    print(ndcg_at_k(array, relevant, 2))
    print(recall_at_k(array, relevant, 3))



if __name__ == "__main__":
    main()
