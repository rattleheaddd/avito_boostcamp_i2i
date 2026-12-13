"""финальная выдача по исходным запросам с проверкой обоих файлов"""

import argparse
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker

from i2i.answers import check, save_answers
from i2i.compare import SETS
from i2i.queries import ROOT
from i2i.features import IDS
from i2i.graph import Block
from i2i.index import by_part
from i2i.models import fit, dataset, raw, training
from i2i.predict import feature_chunks, write, INFER

MODELS = SETS["lambda"]
TRAIN_DAYS = [6, 5, 4, 3, 2, 1]
FRACTION = 0.105
EXTRA = "rich"


def final_fit(path, extra):
    path.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    data = training(TRAIN_DAYS, "all", fraction=FRACTION, load=lambda d: dataset(d, extra))
    print(data[0].shape, data[1].sum(), flush=True)
    names = data[-1]
    for name in MODELS:
        if name in ("lgb", "cat", "rank"):
            model = fit(data, name)
            model.save_model(str(path / f"{name}.model"))
            print(name, round(perf_counter() - start, 1), flush=True)
    del data
    from i2i.tune import sample, learn
    for name in MODELS:
        if name.startswith(("hard_", "random_")):
            kind, objective = name.split("_", 1)
            data = sample(TRAIN_DAYS, extra, kind, seed=42)
            assert names == data[-1]
            model = learn(data, objective)
            model.save_model(str(path / f"{name}.model"))
            del data
            print(name, round(perf_counter() - start, 1), flush=True)
    meta = {"columns": names, "extra": extra, "models": MODELS, "days": TRAIN_DAYS, "fraction": FRACTION}
    (path / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_fit(path):
    meta = json.loads((path / "model.json").read_text(encoding="utf-8"))
    models = []
    for name in meta["models"]:
        file = str(path / f"{name}.model")
        if name not in ("cat", "rank"):
            model = lgb.Booster(model_file=file)
        elif name == "cat":
            model = CatBoostClassifier().load_model(file)
        else:
            model = CatBoostRanker().load_model(file)
        models.append(model)
    return meta, models


def complete(part, q, ranked):
    # при нехватке позиций просматриваем все допустимые объявления в группе
    result = q.select("qid", "request_id").join(ranked, on="qid", how="left", validate="1:1")
    short = result.filter(pl.col("predictions").list.len().fill_null(0) < 10)
    if short.height:
        sample = q.join(short.select("qid"), on="qid", how="semi").sort("qid")
        block = Block(0, part, sample)
        score = block.by_item((1 + 4 * block.fav + 14 * block.msg) / (1 + block.age / 6) ** 1.2)
        updated = []
        for j, row in enumerate(short.sort("qid").iter_rows(named=True)):
            current = row["predictions"] or []
            excluded = block.blocked.filter(pl.col("q") == j)["i"].to_numpy()
            seen = set(block.ids[excluded]).union(current)
            possible = np.flatnonzero(block.market == block.market[block.anchor[j]])
            for idx in possible[np.lexsort((block.ids[possible], -score[possible]))]:
                item = int(block.ids[idx])
                if item not in seen:
                    current.append(item)
                    if len(current) == 10:
                        break
            updated.append(current)
        filled = short.sort("qid").with_columns(pl.Series("predictions", updated, dtype=pl.List(pl.Int32)))
        result = pl.concat([result.join(short.select("qid"), on="qid", how="anti"), filled])
    return result.select("request_id", "predictions")


def top(frame, scores):
    if not np.all(np.isfinite(scores)):
        raise ValueError("В выдаче есть некорректные оценки")
    return (frame.select(IDS).with_columns(pl.Series("score", scores))
            .group_by("qid").agg(pl.col("item_id")
                                 .sort_by(["score", "item_id"], descending=[True, False])
                                 .head(10).alias("predictions")))


def score_block(part, q, meta, models, context):
    from i2i.context import attach
    from i2i.features import features
    from i2i.pool import build_pool
    from i2i.intent import intent
    from i2i.walk import walk

    b = Block(0, part, q)
    pool = build_pool(b)
    frames = [features(b, pool), intent(b, pool).drop(IDS)]
    if meta["extra"] == "rich":
        frames.append(walk(b, pool)[0].drop(IDS))
    frame = attach(pl.concat(frames, how="horizontal"), *context)
    x = frame.select(meta["columns"]).to_numpy()
    s = np.stack([raw(model, x).astype(np.float32) for model in models], axis=1)
    return frame.select(IDS).with_columns(pl.Series("score", s.mean(axis=1)))


def predict_part(part, q, meta, models):
    pieces = []
    keys = []
    for chunk in feature_chunks(part, q, meta["extra"]):
        keys.append(chunk.select(IDS))
        x = chunk.select(meta["columns"]).to_numpy()
        pred = np.stack([raw(model, x).astype(np.float32) for model in models], axis=1)
        pieces.append(pred.mean(axis=1))
    ranked = top(pl.concat(keys), np.concatenate(pieces)) if keys else pl.DataFrame(
        schema={"qid": pl.Int32, "predictions": pl.List(pl.Int32)})
    return complete(part, q, ranked)


def submit(path, resume=False, ready_only=False):
    start = perf_counter()
    meta, models = load_fit(path)
    blocks = by_part(0)
    result = []
    for part, q in sorted(blocks.items()):
        file = path / f"predictions{part}.parquet"
        needed = "walk" if meta["extra"] == "rich" else "base"
        if ready_only and not (INFER / f"{needed}{part}.parquet").exists():
            continue
        # после переобучения не используем блоки предыдущей версии
        if resume and file.exists() and file.stat().st_mtime_ns >= (path / "model.json").stat().st_mtime_ns:
            out = pl.read_parquet(file)
        else:
            out = predict_part(part, q, meta, models)
            write(out, file)
        result.append(out)
        print(part, out.height, round(perf_counter() - start, 1), flush=True)
    if len(result) != len(blocks):
        print("Обработано блоков", len(result), "из", len(blocks))
        return
    save_answers(pl.concat(result), path)
    check(path)
    print("seconds", round(perf_counter() - start, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", choices=["full", "rich"], default=EXTRA)
    parser.add_argument("--stage", choices=["train", "predict", "resume", "ready", "all"], default="all")
    args = parser.parse_args()
    location = ROOT / f"submission_{args.extra}"
    if args.stage in ("train", "all"):
        final_fit(location, args.extra)
    if args.stage != "train":
        submit(location, args.stage in ("resume", "ready"), args.stage == "ready")
