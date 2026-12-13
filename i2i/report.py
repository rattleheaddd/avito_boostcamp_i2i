"""полнота кандидатов до ранжирования и результаты на отложенных сутках"""

import numpy as np
import polars as pl

from i2i.queries import ROOT, queries
from i2i.features import feature_path
from i2i.pool import SOURCES


def before_ranking(day):
    q = queries(day)
    ranks = [source + "_rank" for source in SOURCES]
    table = pl.read_parquet(feature_path(day), columns=["qid", "item_id", "label", *ranks])
    # фиксированный порядок для замера полноты без обученной модели
    weights = [1.5, 1, 0.8, 0.2, 0.35, 0.25, 1.25, 0.12, 0.12]
    score = pl.sum_horizontal([w / (5 + pl.col(source)) for w, source in zip(weights, ranks)])
    ordered = table.with_columns(score.alias("score")).sort(["qid", "score", "item_id"],
                                                            descending=[False, True, False])
    hit = (ordered.with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("pos"))
           .filter(pl.col("label") == 1))
    by_request = 1 / q["relevant"].list.len().to_numpy()
    gains = by_request[hit["qid"].to_numpy()] / len(q)
    report = {"requests": len(q), "candidates": len(table), "pool": gains.sum(),
              "before100": gains[hit["pos"].to_numpy() <= 100].sum()}
    for name in SOURCES:
        report[name] = gains[hit[name + "_rank"].is_not_null().to_numpy()].sum()
    return report


def paired(result, ref):
    assert result["request_id"].equals(ref["request_id"])
    d = result["ndcg"] - ref["ndcg"]
    sums = result.select("user_id").with_columns((d - d.mean()).alias("delta")).group_by("user_id").sum()
    se = np.linalg.norm(sums["delta"].to_numpy()) / len(result)
    return np.round([d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se], 7)


def show(day):
    print(day, "sources", before_ranking(day))
    path = ROOT / f"reference{day}.parquet"
    ref = pl.read_parquet(path) if path.exists() else None
    for path in sorted(ROOT.glob(f"metric_*_{day}_42_*.parquet")):
        result = pl.read_parquet(path)
        avg = result.select("pool", "recall100", "ndcg").mean().row(0)
        print(path.stem, np.round(avg, 7), paired(result, ref) if ref is not None else "")


def segment_report():
    # повторно попавшие в выборку покупатели должны оставаться в одном кластере
    pieces = []
    for day in (1, 2):
        ref = pl.read_parquet(ROOT / f"reference{day}.parquet")
        best = pl.read_parquet(ROOT / f"metric_mix_rich_8_3_{day}_42_lambda.parquet")
        counts = (pl.scan_parquet(feature_path(day)).group_by("qid")
                  .agg(pl.col("seen").sum().alias("n")).collect())
        segments = (ref.select("qid", "user_id", pl.col("ndcg").alias("old"))
                    .join(best.select("qid", "ndcg"), on="qid")
                    .join(counts, on="qid", how="left").fill_null(0)
                    .with_columns(pl.when(pl.col("n") == 0).then(0).when(pl.col("n") <= 10)
                                  .then(1).otherwise(2).alias("level")))
        print(day, segments.group_by("level").agg(pl.len(), pl.col("old").mean(),
                                                  pl.col("ndcg").mean()).sort("level").rows())
        pieces.append(segments.group_by("user_id").agg(
            (pl.col("ndcg") - pl.col("old")).sum().alias(f"d{day}"), pl.len().alias(f"n{day}")))
    users = pieces[0].join(pieces[1], on="user_id", how="full", coalesce=True).fill_null(0)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(100):
        idx = rng.integers(len(users), size=(50, len(users)))
        daily = [users[f"d{d}"].to_numpy()[idx].sum(axis=1) / users[f"n{d}"].to_numpy()[idx].sum(axis=1)
                 for d in (1, 2)]
        samples.extend((daily[0] + daily[1]) / 2)
    print("users", len(users), "bootstrap", np.percentile(samples, [2.5, 97.5]))


if __name__ == "__main__":
    for d in [2, 1]:
        show(d)
    if all((ROOT / f"reference{d}.parquet").exists() for d in (1, 2)):
        segment_report()
