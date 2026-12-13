"""сравнение заранее заданных ансамблей на одинаковых запросах"""

import argparse

import numpy as np
import polars as pl

from i2i.queries import ROOT, queries
from i2i.features import IDS
from i2i.models import compare, measure

SETS = {
    "classic": ["lgb", "cat", "rank"],
    "lambda": ["lgb", "cat", "rank", "hard_lambdarank"],
    "weighted": ["lgb", "cat", "rank", "hard_lambdarank", "random_weighted"],
    "compact": ["cat", "random_weighted", "hard_lambdarank"],
    "boost": ["hard_lambdarank", "random_weighted"],
    "pair": ["rank", "hard_lambdarank"],
    "diverse": ["cat", "rank", "hard_lambdarank", "random_weighted"],
    "soft": ["lgb", "cat", "rank", "random_lambdarank"],
}


def mix(table, names):
    return table.select(names).to_numpy().mean(axis=1)


def scoring_check(scores, q):
    names = SETS["lambda"]
    scaled = scores.select((pl.col(names) - pl.col(names).mean().over("qid"))
                           / (pl.col(names).std(ddof=0).over("qid") + 1e-6))
    positions = scores.select(pl.col(names).rank("ordinal", descending=True).over("qid")).to_numpy()
    positions = positions.astype(np.float32)
    for name, values in [("standard", mix(scaled, names)), ("rrf", (1 / (5 + positions)).mean(axis=1)),
                         ("log_rank", -np.log(positions).mean(axis=1))]:
        print(name, measure(scores, q, values)["ndcg"].mean())


def evaluate(day, extra, first, last):
    key = f"{first}_{last}_{day}_42"
    standard = pl.read_parquet(ROOT / f"scores_{extra}_all_{key}.parquet")
    other = pl.read_parquet(ROOT / f"scores_tune_{extra}_{key}.parquet")
    assert standard.select(*IDS, "label").equals(other.select(*IDS, "label"))
    scores = standard.hstack(other.drop(*IDS, "label"))
    q = queries(day)
    for mode, names in SETS.items():
        values = mix(scores, names)
        result = measure(scores, q, values)
        print(mode, end=" ")
        compare(result, day)
        result.write_parquet(ROOT / f"metric_mix_{extra}_{key}_{mode}.parquet")
    scoring_check(scores, q)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", default="rich")
    parser.add_argument("--older", action="store_true")
    args = parser.parse_args()
    for d in ((4, 3) if args.older else (2, 1)):
        evaluate(d, args.extra, 8, 5 if args.older else 3)
