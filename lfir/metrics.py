"""
Evaluation measures.

Relevance: grade 2 = true match, grade 1 = plausible candidate, 0 = not relevant.
  P@k, R@k, F1@k : binary, relevant = grade >= 1
  Success@k      : 1 if the TRUE match (grade 2) is in the top k  (= Recall@k of the true match)
  MRR            : reciprocal rank of the true match (0 if not retrieved in top 100)
  DCG@k / NDCG@k : graded, gain = 2^grade - 1, log2 discount
  AP             : average precision with relevant = grade >= 1 (for MAP)
"""
import math


def evaluate_query(ranked, rels, k=5):
    """ranked: list of docnos (best first); rels: dict docno -> grade (>0 only)."""
    n_rel = sum(1 for g in rels.values() if g >= 1)
    topk = ranked[:k]
    hits = [1 if rels.get(d, 0) >= 1 else 0 for d in topk]
    p = sum(hits) / k
    r = sum(hits) / n_rel if n_rel else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0

    true = [d for d, g in rels.items() if g == 2]
    rr, success1, successk = 0.0, 0.0, 0.0
    for pos, d in enumerate(ranked, 1):
        if d in true:
            rr = 1.0 / pos
            success1 = 1.0 if pos == 1 else 0.0
            successk = 1.0 if pos <= k else 0.0
            break

    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(topk))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    ndcg = dcg / idcg if idcg else 0.0

    hit_count, ap = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if rels.get(d, 0) >= 1:
            hit_count += 1
            ap += hit_count / i
    ap = ap / n_rel if n_rel else 0.0
    return {f"P@{k}": p, f"R@{k}": r, f"F1@{k}": f1, "Success@1": success1, f"Success@{k}": successk,
            "MRR": rr, f"DCG@{k}": dcg, f"NDCG@{k}": ndcg, "MAP": ap}


def mean(dicts):
    keys = dicts[0].keys()
    return {k: sum(d[k] for d in dicts) / len(dicts) for k in keys}


def paired_randomization(a, b, trials=10000, seed=0):
    """Two-sided paired randomization (permutation) test on per-query scores."""
    import random
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs) / len(diffs))
    count = 0
    for _ in range(trials):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= obs - 1e-12:
            count += 1
    return (count + 1) / (trials + 1)
