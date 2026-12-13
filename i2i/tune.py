"""сравнение способов подбора отрицательных примеров и функций потерь"""

import argparse
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl

from i2i.queries import ROOT, queries
from i2i.features import IDS
from i2i.models import columns, dataset, measure, compare, raw


def sample(days, extra, kind, seed):
    batches, sizes, weights = [], [], []
    for d in days:
        table = dataset(d, extra)
        names = columns(table.collect_schema().names(), "all")
        rnd = pl.struct(IDS).hash(seed=seed + d) % 10000
        if kind == "hard":
            # включаем сильнейших кандидатов из разных источников независимо от метки
            head = ((pl.col("personal_rank") <= 18) | (pl.col("interest_pos") <= 20)
                    | (pl.col("multi_rank") <= 14) | (pl.col("itemcf_rank") <= 10)
                    | (pl.col("cf_rank") <= 8))
            keep = head.fill_null(False) | (rnd < 350)
        else:
            keep = (rnd < 1050) | (pl.col("label") == 1)
        frame = table.filter(keep).select("qid", "label", *names).collect()
        sizes.append(frame.group_by("qid", maintain_order=True).len()["len"].to_numpy())
        assert frame["qid"].is_sorted()
        rel = queries(d)["relevant"].list.len().to_numpy().astype(np.int64)
        ideal = np.cumsum(1 / np.log2(np.arange(10) + 2))[np.minimum(10, rel) - 1]
        weights.append(1 / ideal[frame["qid"].to_numpy()])
        batches.append(frame)
    frame = pl.concat(batches)
    return (frame.select(names).to_numpy(), frame["label"].to_numpy(), np.concatenate(sizes).astype(np.int64),
            np.concatenate(weights).astype(np.float32), names)


def learn(data, objective, seed=42):
    x, y, sizes, weight, names = data
    ranker = objective in ("lambdarank", "rank_xendcg")
    if ranker:
        good = np.add.reduceat(y, np.r_[0, sizes.cumsum()[:-1]]) > 0
        keep = np.repeat(good, sizes)
        x, y, sizes, weight = x[keep], y[keep], sizes[good], weight[keep]
    ds = lgb.Dataset(x, label=y, group=sizes if ranker else None,
                     weight=weight if objective == "weighted" else None, feature_name=names)
    params = dict(objective=objective if ranker else "binary", num_leaves=18, min_data_in_leaf=185,
                  learning_rate=0.055, force_col_wise=True, seed=seed, verbosity=-1,
                  num_threads=5, lambda_l2=2.5, feature_fraction=0.9)
    if objective == "lambdarank":
        params.update(lambdarank_truncation_level=12, label_gain=[0, 1])
    return lgb.train(params, ds, num_boost_round=160)


def experiment(train_days, valid_days, extra, kinds, objectives, seed=42):
    assert min(train_days) > max(valid_days)
    start = perf_counter()
    models = {}
    for kind in kinds:
        data = sample(train_days, extra, kind, seed)
        names = data[-1]
        print(kind, data[0].shape, data[1].sum(), flush=True)
        for obj in objectives:
            key = kind + "_" + obj
            models[key] = learn(data, obj, seed)
            print(key, round(perf_counter() - start, 1), flush=True)
        del data
    for day in valid_days:
        q = queries(day)
        pieces = []
        for frame in dataset(day, extra).collect_batches(chunk_size=180000):
            x = frame.select(names).to_numpy()
            preds = {mode: raw(model, x).astype(np.float32) for mode, model in models.items()}
            pieces.append(frame.select(*IDS, "label").hstack(pl.DataFrame(preds)))
        scores = pl.concat(pieces)
        key = f"tune_{extra}_{max(train_days)}_{min(train_days)}_{day}_{seed}"
        scores.write_parquet(ROOT / f"scores_{key}.parquet")
        for mode in models:
            print(key, mode, end=" ")
            compare(measure(scores, q, scores[mode].to_numpy()), day)
        del pieces, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, nargs="+", default=[8, 7, 6, 5, 4, 3])
    parser.add_argument("--valid", type=int, nargs="+", default=[2, 1])
    parser.add_argument("--extra", default="intent")
    parser.add_argument("--kinds", nargs="+", default=["random", "hard"])
    parser.add_argument("--objectives", nargs="+", default=["weighted", "lambdarank", "rank_xendcg"])
    args = parser.parse_args()
    experiment(args.train, args.valid, args.extra, args.kinds, args.objectives)
