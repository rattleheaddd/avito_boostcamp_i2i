"""кандидаты из истории покупателя, графа объявлений и локального спроса"""

import argparse
from time import perf_counter

import numpy as np
import polars as pl

from i2i.queries import ROOT, queries
from i2i.graph import Block, KEY, graph, user_cf, take_top, to_frame, keep_neighbors
from i2i.index import by_part

BASE = ["personal", "cf"]
GRAPH = ["itemcf", "cosine", "session", "v2m"]
REST = ["multi", "city", "popular"]
SOURCES = BASE + GRAPH + REST


def multi(b):
    # распространяем интерес с нескольких недавно изученных товаров на соседей
    strength = (1 + 1.4 * b.fav + 3.0 * b.msg) / (1 + b.age / 96) ** 0.60
    row = b.matrix(strength)
    size = (b.length + 6).astype(np.float32)
    audience = (b.audience + 10)
    # нормализация с обеих сторон ограничивает влияние популярных товаров
    row.data *= audience[b.item] ** -0.38 / size[b.actor] ** 0.44
    left = row[b.user]
    left.data *= (1 + b.age[b.pair] / 6) ** -0.42
    left.data *= np.where(left.indices == b.anchor[b.qrow], 1.6, 1)
    transpose = row.T.tocsr()
    chunks = []
    for start in range(0, b.n, 128):
        sub = left[start:start + 128]
        sim = sub @ transpose
        buyers = b.user[start:start + 128]
        sim.data[sim.indices == np.repeat(buyers, np.diff(sim.indptr))] = 0
        sim = keep_neighbors(sim, 160)
        sim.data **= 1.3
        raw = to_frame(sim @ row, "multi")
        raw = take_top(raw, "multi", 75).with_columns((pl.col("q") + start).alias("q"))
        chunks.append(raw)
    return pl.concat(chunks)


def demand(b):
    # сортируем активные предложения одной локации и всего региона
    w = (1 + 4 * b.fav + 14 * b.msg) / (1 + b.age / 6) ** 1.2
    pop = b.by_item(w)
    table = pl.DataFrame({"i": np.arange(b.size, dtype=np.int32), "m": b.market,
                          "loc": b.loc, "demand": pop})
    anchor = pl.DataFrame({"q": b.q, "m": b.market[b.anchor], "loc": b.loc[b.anchor]})
    result = []
    for name, keys, count in [("popular", ["m"], 20), ("city", ["m", "loc"], 15)]:
        best = (table.sort(["demand", "i"], descending=[True, False])
                .group_by(keys).head(count)
                .with_columns(pl.int_range(1, pl.len() + 1).over(keys).cast(pl.Int32).alias(name + "_rank")))
        result.append(anchor.join(best, on=keys).select(*KEY, name + "_rank"))
    return result[0].join(result[1], on=KEY, how="full", coalesce=True)


def build_pool(b):
    pool = b.personal()
    for source in [user_cf, graph, multi, demand]:
        pool = pool.join(source(b), on=KEY, how="full", coalesce=True)
    pool = pool.join(b.blocked, on=KEY, how="anti").sort(KEY)
    q = pool["q"].to_numpy()
    i = pool["i"].to_numpy()
    assert np.all(b.market[i] == b.market[b.anchor[q]])
    assert np.all(i != b.anchor[q])
    assert pool.n_unique(KEY) == pool.height
    return pool.with_columns(pl.Series("qid", b.requests["qid"].to_numpy()[q]),
                             pl.Series("item_id", b.ids[i]))


def tagged(frame, q):
    # добавляем метки только после формирования всех кандидатов
    rel = q.select("qid", "relevant").explode("relevant").rename({"relevant": "item_id"})
    return (frame.join(rel.with_columns(pl.lit(1, dtype=pl.UInt8).alias("label")),
                       on=["qid", "item_id"], how="left")
            .with_columns(pl.col("label").fill_null(0)))


def recall(frame, q):
    weights = 1 / q["relevant"].list.len().to_numpy()
    pos = frame.filter(pl.col("label") == 1)
    match = {s: pos[s + "_rank"].is_not_null().to_numpy() for s in SOURCES}
    base = match["personal"] | match["cf"]
    matches = weights[pos["qid"].to_numpy()]
    def rate(mask):
        return round(matches[mask].sum() / len(weights), 6)
    print("total", frame.height, len(q), "base", rate(base), "full", round(matches.sum() / len(weights), 6))
    for name in SOURCES:
        print(name, rate(match[name]), "extra", rate(match[name] & ~base))
    print("graph + base", rate(base | np.logical_or.reduce([match[s] for s in GRAPH])), flush=True)


def cached(day, part):
    return ROOT / f"pool{day}" / f"{part}.parquet"


def generate(day):
    start = perf_counter()
    data = by_part(day)
    cached(day, 0).parent.mkdir(exist_ok=True)
    for part, q in sorted(data.items()):
        path = cached(day, part)
        if not path.exists():
            b = Block(day, part, q)
            pool = build_pool(b)
            pool.write_parquet(path)
            del b, pool
        if part % 12 == 0:
            print(day, part, round(perf_counter() - start, 1), flush=True)
    if day:
        frame = pl.concat([pl.read_parquet(cached(day, p), columns=["qid", "item_id"] +
                                           [s + "_rank" for s in SOURCES]) for p in data])
        q = queries(day)
        recall(tagged(frame, q), q)
    print("done", day, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", nargs="+", type=int)
    for d in parser.parse_args().days:
        generate(d)
