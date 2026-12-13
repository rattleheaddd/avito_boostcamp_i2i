"""прямые и косвенные связи между товарами на двудольном графе"""

import argparse
from time import perf_counter

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from i2i.queries import ROOT, queries
from i2i.features import IDS, feature_path, features
from i2i.graph import Block, keep_neighbors
from i2i.index import by_part
from i2i.pool import cached, tagged


def transfer(seed, matrix, trans, buyers, diagonal):
    # переходим от исходных товаров к другим покупателям, затем к их объявлениям
    similarity = seed @ trans
    similarity.data[similarity.indices == np.repeat(buyers, np.diff(similarity.indptr))] = 0
    similarity.eliminate_zeros()
    scores = similarity @ matrix
    # исключаем возврат в исходный товар по той же связи
    repeat = seed.multiply(diagonal) - seed.multiply(matrix[buyers].power(2))
    scores = (scores - repeat).tocsr()
    scores.data[scores.data < 1e-7] = 0
    scores.eliminate_zeros()
    return scores


def walk(b, pool, evaluate=False):
    activity = (1 + 0.35 * np.log1p(b.views) + 0.8 * b.fav + 1.6 * b.msg) / (1 + b.age / 168) ** 0.3
    freq = b.by_item(activity)
    mass = np.bincount(b.actor, weights=activity)
    weights = activity / ((freq[b.item] + 10) ** 0.42 * (mass[b.actor] + 6) ** 0.5)
    matrix = b.matrix(weights)
    trans = matrix.T.tocsr()
    diag = b.by_item(matrix.data ** 2)
    personal = matrix[b.user]
    personal.data = (activity[b.pair] ** 0.7 / (1 + b.age[b.pair] / 3) ** 0.65).astype(np.float32)
    personal.data[personal.indices == b.anchor[b.qrow]] *= 1.5
    seeds = keep_neighbors(personal.copy(), 18)
    which, ids = pool["q"].to_numpy(), pool["i"].to_numpy()
    ind = np.r_[0, np.bincount(which, minlength=b.n).cumsum()]
    labels = ["path", "two_step", "direct_path"]
    out = np.zeros((len(pool), 3), dtype=np.float32)
    retrieved = []
    for start in range(0, b.n, 64):
        stop = min(b.n, start + 64)
        buyers = b.user[start:stop]
        first = transfer(seeds[start:stop], matrix, trans, buyers, diag)
        direct = personal[start:stop].copy()
        direct.data.fill(1)
        unseen = first - first.multiply(direct)
        bridge = keep_neighbors(unseen, 24)
        # второй переход использует только новые для покупателя товары
        second = transfer(bridge, matrix, trans, buyers, diag)
        anchor = csr_matrix((np.ones(len(buyers), dtype=np.float32),
                             (np.arange(len(buyers)), b.anchor[start:stop])), shape=bridge.shape)
        local = transfer(anchor, matrix, trans, buyers, diag)
        pos = slice(ind[start], ind[stop])
        q, i = which[pos] - start, ids[pos]
        for j, rank in enumerate((first, second, local)):
            if len(q):
                out[pos, j] = np.asarray(rank[q, i]).ravel()
        if evaluate:
            # добавляем только неизвестные покупателю товары за пределами основного набора
            new = [keep_neighbors(r - r.multiply(direct), 65) for r in (first, second)]
            links = (new[0] + new[1]).tocsr()
            rows = np.repeat(np.arange(stop - start, dtype=np.int32), np.diff(links.indptr))
            cols = links.indices.astype(np.int32)
            if len(cols):
                values = {name: np.asarray(rank[rows, cols]).ravel()
                          for name, rank in zip(labels, (first, second, local))}
                retrieved.append(pl.DataFrame({"q": rows + start, "i": cols, **values}))
    frame = pool.select(IDS).hstack(pl.DataFrame(out, schema=labels, orient="row"))
    frame = frame.with_columns(pl.col(labels).rank("min", descending=True)
                               .over("qid").cast(pl.Float32).name.suffix("_pos"))
    if not evaluate or not retrieved:
        return frame, None
    new = pl.concat(retrieved).join(pool.select("q", "i"), on=["q", "i"], how="anti").sort(["q", "i"])
    if not new.height:
        return frame, None
    rows, items = new["q"].to_numpy(), new["i"].to_numpy()
    assert np.all(b.market[items] == b.market[b.anchor[rows]])
    new = new.with_columns(pl.Series("qid", b.requests["qid"].to_numpy()[rows]), pl.Series("item_id", b.ids[items]))
    order = (pl.concat([frame.select("qid", *labels), new.select("qid", *labels)])
             .select(pl.col(labels).rank("min", descending=True).over("qid").cast(pl.Float32).name.suffix("_pos"))
             .tail(len(new)))
    return frame, new.hstack(order).with_columns(pl.lit(None, dtype=pl.Float32).alias("shared"))


def walk_path(day):
    return ROOT / f"walk{day}.parquet"


def more_path(day):
    return ROOT / f"novel{day}.parquet"


def prepare(day):
    start = perf_counter()
    data = by_part(day)
    parts, extras = [], []
    for part, subset in sorted(data.items()):
        b = Block(day, part, subset)
        pool = pl.read_parquet(cached(day, part))
        frame, candidates = walk(b, pool, evaluate=True)
        parts.append(frame)
        if candidates is not None:
            extras.append(features(b, candidates))
        del b, pool
        if part % 16 == 0:
            print(day, part, round(perf_counter() - start, 1), flush=True)
    combined = pl.concat(parts).sort(IDS)
    keys = pl.read_parquet(feature_path(day), columns=IDS)
    assert keys.equals(combined.select(IDS))
    combined.write_parquet(walk_path(day))
    q = queries(day)
    bonus = tagged(pl.concat(extras), q).sort(IDS)
    assert not bonus.join(keys, on=IDS, how="semi").height
    bonus.write_parquet(more_path(day))
    labels = bonus.filter(pl.col("label") == 1)
    extra = (1 / q["relevant"].list.len().to_numpy())[labels["qid"].to_numpy()].sum() / len(q)
    print(day, "new", len(bonus), "increment", extra, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="+")
    for d in parser.parse_args().days:
        prepare(d)
