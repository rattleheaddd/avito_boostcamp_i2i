"""временная валидация и ранжирование объявлений"""

import argparse
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker

from i2i.queries import ROOT, queries
from i2i.features import IDS, feature_path
from i2i.pool import BASE, GRAPH, REST, SOURCES

GRAPH_COLS = [
    "itemcf_rank", "cosine_rank", "session_rank", "v2m_rank", "shared", "cosine",
    "itemcf", "weighted", "co_fav", "co_msg", "session", "nearby", "forward", "v2m",
    "v2m_count", "v2m_fast", "from_anchor", "to_anchor",
]
CONTEXT = ["anchor_gap", "before_anchor", "same_second", "anchor_age", "anchor_views",
           "anchor_saved", "anchor_contact", "same_place", "anchor_audience", "affinity"]
VARIANTS = {
    "base": BASE,
    "anchor": BASE + GRAPH,
    "multi": BASE + ["multi"],
    "combined": BASE + GRAPH + ["multi"],
    "all": SOURCES,
    "no_graph": BASE + REST,
    "session": BASE + ["session", "v2m"],
    "item": BASE + ["itemcf", "cosine"],
}


def columns(names, variant):
    remove = set(IDS + ["label"])
    sources = VARIANTS[variant]
    if not set(sources).intersection(GRAPH):
        remove.update(GRAPH_COLS + CONTEXT)
    if variant == "item":
        remove.update(["session", "session_rank", "nearby", "forward", "v2m", "v2m_rank",
                       "v2m_count", "v2m_fast"])
    if variant == "session":
        remove.update(["itemcf_rank", "cosine_rank", "shared", "cosine", "itemcf", "weighted",
                       "co_fav", "co_msg", "from_anchor", "to_anchor"])
    if "multi" not in sources:
        remove.update(["multi", "multi_rank"])
    if "popular" not in sources:
        remove.update(["popular_rank", "city_rank"])
    return [name for name in names if name not in remove]


def included(variant):
    if variant == "all":
        return pl.lit(True)
    return pl.any_horizontal([pl.col(s + "_rank").is_not_null() for s in VARIANTS[variant]])


def training(days, variant, fraction=0.13, seed=42, load=None):
    # единообразно прореживаем отрицательные примеры только при обучении
    parts, sizes = [], []
    for d in days:
        frame = load(d) if load else pl.scan_parquet(feature_path(d))
        keep = (pl.struct(IDS).hash(seed=seed + d) % 10000 < round(10000 * fraction)) | (pl.col("label") == 1)
        frame = frame.filter(included(variant), keep)
        names = columns(frame.collect_schema().names(), variant)
        table = frame.select("qid", "label", *names).collect()
        assert table["qid"].is_sorted()
        sizes.append(table.group_by("qid", maintain_order=True).len()["len"].to_numpy())
        parts.append(table)
    frame = pl.concat(parts)
    x = frame.select(names).to_numpy()
    y = frame["label"].to_numpy()
    return x, y, np.concatenate(sizes).astype(np.int64), names


def fit(data, model_name="lgb", seed=42, trees=None, depth=6):
    x, y, counts, names = data
    if model_name == "lgb":
        dataset = lgb.Dataset(x, label=y, feature_name=names)
        params = dict(objective="binary", num_leaves=16, min_data_in_leaf=170, learning_rate=0.061,
                      num_threads=6, seed=seed, verbosity=-1, force_col_wise=True, lambda_l2=2.0)
        model = lgb.train(params, dataset, num_boost_round=trees or 145)
        gain = model.feature_importance(importance_type="gain")
        print("gain", [names[j] for j in np.argsort(-gain)[:15]], flush=True)
    else:
        params = dict(iterations=trees or 195, depth=depth, learning_rate=0.086, l2_leaf_reg=4,
                      random_seed=seed, thread_count=6, allow_writing_files=False, verbose=False)
        if model_name == "cat":
            model = CatBoostClassifier(**params).fit(x, y)
        elif model_name == "rank":
            groups = np.repeat(np.arange(len(counts)), counts)
            good = np.bincount(groups, weights=y)[groups] > 0
            model = CatBoostRanker(loss_function="QuerySoftMax", **params).fit(
                x[good], y[good], group_id=groups[good])
        else:
            raise ValueError(model_name)
    return model


def raw(model, x):
    if isinstance(model, lgb.Booster):
        return model.predict(x, raw_score=True, num_threads=6)
    if isinstance(model, CatBoostClassifier):
        return model.predict(x, prediction_type="RawFormulaVal", thread_count=6)
    return model.predict(x, thread_count=6)


def measure(frame, q, scores):
    # порядок по идентификатору при равных оценках одинаков в проверке и выгрузке
    qid, item_id, y = (frame[name].to_numpy() for name in ["qid", "item_id", "label"])
    if not np.all(np.isfinite(scores)):
        raise ValueError("Некорректные оценки модели")
    order = np.lexsort((item_id, -scores, qid))
    count = np.bincount(qid, minlength=len(q))
    rank = np.arange(len(qid)) - np.repeat(count.cumsum() - count, count)
    hit = y[order] == 1
    pos = rank[hit]
    which = qid[order[hit]]
    rel = q["relevant"].list.len().to_numpy().astype(np.int64)
    discount = 1 / np.log2(np.arange(10) + 2)
    ideal = np.cumsum(discount)[np.minimum(rel, 10) - 1]
    top = pos < 10
    ndcg = np.bincount(which[top], discount[pos[top]], minlength=len(q)) / ideal
    recall = np.bincount(which[pos < 100], minlength=len(q)) / rel
    pool = np.bincount(which, minlength=len(q)) / rel
    return q.select("qid", "user_id", "request_id").with_columns(
        pl.Series("pool", pool), pl.Series("recall100", recall), pl.Series("ndcg", ndcg))


def compare(result, day):
    stats = result.select("pool", "recall100", "ndcg").mean().row(0)
    print(day, "pool, recall100, ndcg", np.round(stats, 7), end=" ")
    baseline = ROOT / f"reference{day}.parquet"
    if baseline.exists():
        old = pl.read_parquet(baseline)
        assert result["request_id"].equals(old["request_id"])
        diff = result["ndcg"] - old["ndcg"]
        # оцениваем стандартную ошибку с группировкой по покупателю
        sums = result.select("user_id").with_columns((diff - diff.mean()).alias("delta")).group_by("user_id").sum()
        se = np.linalg.norm(sums["delta"].to_numpy()) / len(result)
        print("delta", round(diff.mean(), 7), "se", round(se, 7), end=" ")
    print(flush=True)


def dataset(day, extra):
    table = pl.scan_parquet(feature_path(day))
    if extra in ("intent", "full", "walk", "rich", "aug"):
        from i2i.intent import intent_path
        other = pl.scan_parquet(intent_path(day))
        table = pl.concat([table, other.drop(IDS)], how="horizontal")
    if extra in ("walk", "rich", "aug"):
        from i2i.walk import walk_path
        paths = pl.scan_parquet(walk_path(day))
        table = pl.concat([table, paths.drop(IDS)], how="horizontal")
    if extra == "aug":
        from i2i.walk import more_path
        novel = pl.scan_parquet(more_path(day))
        table = pl.concat([table, novel], how="diagonal").sort(IDS)
    if extra in ("context", "full", "rich", "aug"):
        from i2i.context import attach, context
        table = attach(table, *context(day))
    return table


def validate(train_days, valid_days, variants, models, fraction=0.13, seed=42, extra="plain"):
    def load(day):
        return dataset(day, extra)
    if min(train_days) <= max(valid_days):
        raise ValueError("Метки обучения должны предшествовать проверке")
    start = perf_counter()
    for variant in variants:
        data = training(train_days, variant, fraction=fraction, seed=seed, load=load)
        print(variant, data[0].shape, data[1].sum(), flush=True)
        names = data[-1]
        fitted = {}
        for mode in models:
            fitted[mode] = fit(data, mode, seed)
            print(mode, round(perf_counter() - start, 1), flush=True)
        del data
        for day in valid_days:
            q = queries(day)
            table = load(day).filter(included(variant))
            rows, parts = [], []
            for chunk in table.collect_batches(chunk_size=200000):
                x = chunk.select(names).to_numpy()
                rows.append(chunk.select(*IDS, "label"))
                parts.append(pl.DataFrame({mode: raw(model, x).astype(np.float32) for mode, model in fitted.items()}))
            frame, scores = pl.concat(rows), pl.concat(parts)
            key = f"{variant}_{max(train_days)}_{min(train_days)}_{day}_{seed}"
            if extra != "plain":
                key = extra + "_" + key
            output = ROOT / f"scores_{key}.parquet"
            frame.hstack(scores).write_parquet(output)
            if len(models) > 1:
                scores = scores.with_columns(pl.mean_horizontal(models).alias("blend"))
            for mode in scores.columns:
                print(key, mode, end=" ")
                result = measure(frame, q, scores[mode].to_numpy())
                compare(result, day)
                result.write_parquet(ROOT / f"metric_{key}_{mode}.parquet")
            del frame, parts, scores, rows
        print(variant, "seconds", round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, nargs="+", default=[4, 3])
    parser.add_argument("--valid", type=int, nargs="+", default=[2, 1])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["all"])
    parser.add_argument("--models", nargs="+", choices=["lgb", "cat", "rank"], default=["lgb"])
    parser.add_argument("--fraction", type=float, default=0.13)
    parser.add_argument("--extra", choices=["plain", "context", "intent", "full", "walk", "rich", "aug"], default="plain")
    args = parser.parse_args()
    validate(args.train, args.valid, args.variants, args.models, args.fraction, extra=args.extra)
