"""поддержка кандидата соседями, заинтересованными в других товарах покупателя"""

import argparse
from time import perf_counter

import numpy as np
import polars as pl

from i2i.queries import ROOT
from i2i.features import IDS, feature_path
from i2i.graph import Block, keep_neighbors, ranges, DAY
from i2i.index import by_part
from i2i.pool import cached

INTENT = ["votes", "evidence", "closest", "interest", "recent_match", "neighbor_saves",
          "neighbor_texts", "neighbor_returns", "later_text", "later_view", "session_match",
          "intent_rate", "top_vote", "agreement"]


def intent(b, pool):
    # оцениваем сходство профилей с поправкой на популярность и активность покупателя
    activity = 1 + 0.38 * np.log1p(b.views) + 0.85 * b.fav + 1.7 * b.msg
    profile = (activity / (1 + b.age / 240) ** 0.4 / (b.audience[b.item] + 10) ** 0.28).astype(np.float32)
    norm = np.sqrt(2 + np.bincount(b.actor, weights=profile ** 2)).astype(np.float32)
    profile /= norm[b.actor]
    graph = b.matrix(profile)
    seed = graph[b.user]
    seed.data *= (1 + b.age[b.pair] / 9) ** -0.48
    seed.data *= np.where(seed.indices == b.anchor[b.qrow], 1.5, 1)
    trans = graph.T.tocsr()
    del graph
    target = pool["i"].to_numpy()
    ind = np.r_[0, np.bincount(pool["q"].to_numpy(), minlength=b.n).cumsum()]
    index = np.full(b.size, -1, dtype=np.int32)
    own = np.zeros(b.size, dtype=np.float32)
    out = np.zeros((len(pool), len(INTENT)), dtype=np.float32)
    for left in range(0, b.n, 192):
        sub = seed[left:left + 192]
        sims = sub @ trans
        buyers = b.user[left:left + 192]
        sims.data[sims.indices == np.repeat(buyers, np.diff(sims.indptr))] = 0
        sims = keep_neighbors(sims, 240)
        for off, (lo, hi) in enumerate(zip(sims.indptr[:-1], sims.indptr[1:])):
            q = left + off
            start, stop = ind[q:q + 2]
            total = int(stop - start)
            if lo == hi or total == 0:
                continue
            items = target[start:stop]
            index[items] = np.arange(total, dtype=np.int32)
            span = slice(*seed.indptr[q:q + 2])
            own[seed.indices[span]] = seed.data[span]
            other = sims.indices[lo:hi]
            row, p = ranges(b.ptr[other], b.ptr[other + 1])
            src = own[b.item[p]]
            # первое действие соседа по одному из общих объявлений
            ptr = np.r_[0, b.length[other].cumsum()[:-1]]
            first = np.minimum.reduceat(np.where(src > 0, b.begin[p], 0), ptr)
            cols = index[b.item[p]]
            valid = cols >= 0
            row, p, cols, src = row[valid], p[valid], cols[valid], src[valid]
            # убираем из сходства вклад самого кандидата, чтобы не считать его причиной интереса к себе
            weight = np.maximum(sims.data[lo:hi][row] - src * profile[p], 0)
            weight[weight < 1e-7] = 0
            decay = 1 / np.sqrt(1 + b.age[p] / 48)
            strong = weight ** 1.65 * decay
            delta = b.begin[p] - first[row]
            after = b.msg_t[p] - first[row]
            def vote(values):
                return np.bincount(cols, weights=values, minlength=total)
            maximum = np.zeros(total, dtype=np.float32)
            np.maximum.at(maximum, cols, weight)
            evidence = vote(strong)
            messages = vote(strong * b.msg[p])
            result = [vote(weight > 0), evidence, maximum, vote(strong * activity[p]),
                      vote(strong * (b.age[p] <= 24)), vote(strong * b.fav[p]), messages,
                      vote(strong * (b.views[p] > 1)), vote(strong * ((after > 0) & (after <= DAY))),
                      vote(strong * ((delta > 0) & (delta <= DAY))),
                      vote(strong * (np.abs(delta) <= 1800)), messages / (evidence + 0.0001),
                      maximum / (sims.data[lo:hi].max() + 1e-7),
                      evidence / (b.audience[items] + 4) ** 0.45]
            out[start:stop] = np.column_stack(result)
            index[items] = -1
            own[seed.indices[span]] = 0
    frame = pool.select(IDS).hstack(pl.DataFrame(out, schema=INTENT, orient="row"))
    return frame.with_columns(pl.col("agreement", "interest", "evidence").rank("min", descending=True)
                              .over("qid").cast(pl.Float32).name.suffix("_pos"))


def intent_path(day):
    return ROOT / f"intent{day}.parquet"


def prepare(day):
    start = perf_counter()
    data = by_part(day)
    parts = []
    for part, subset in sorted(data.items()):
        b = Block(day, part, subset)
        pool = pl.read_parquet(cached(day, part))
        parts.append(intent(b, pool))
        del b, pool
        if part % 16 == 0:
            print(day, part, round(perf_counter() - start, 1), flush=True)
    combined = pl.concat(parts).sort(IDS)
    keys = pl.read_parquet(feature_path(day), columns=IDS)
    assert keys.equals(combined.select(IDS))
    combined.write_parquet(intent_path(day))
    print(day, combined.shape, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="+")
    for day in parser.parse_args().days:
        prepare(day)
