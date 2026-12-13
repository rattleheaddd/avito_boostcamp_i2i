"""признаки запроса, кандидата и связи с исходным объявлением"""

import argparse
from time import perf_counter

import numpy as np
import polars as pl

from i2i.queries import ROOT, queries
from i2i.graph import Block, HOUR, DAY
from i2i.index import by_part
from i2i.pool import cached, tagged, build_pool

IDS = ["qid", "item_id"]


def lookup(keys, target):
    idx = np.minimum(np.searchsorted(keys, target), len(keys) - 1)
    return idx, keys[idx] == target


def activity(b):
    # спрос и конверсии с разными горизонтами
    t = b.cut - b.t
    metrics = {"audience": b.audience, "saves": b.by_item(b.fav), "contacts": b.by_item(b.msg)}
    for hours in [1, 6, 24, 72, 168]:
        mask = b.age <= hours
        metrics[f"buyers{hours}"] = b.by_item(mask)
        if hours in (6, 24, 168):
            metrics[f"messages{hours}"] = b.by_item(b.msg_t >= b.cut - hours * HOUR)
            metrics[f"favorites{hours}"] = b.by_item(b.fav_t >= b.cut - hours * HOUR)
    age = np.zeros(b.size, dtype=np.int32)
    last = np.full(b.size, 10**8, dtype=np.int32)
    np.maximum.at(age, b.item, b.cut - b.begin)
    np.minimum.at(last, b.item, b.cut - b.last)
    metrics["item_age"] = age / np.float32(HOUR)
    metrics["item_last"] = last / np.float32(HOUR)
    metrics["views_per_user"] = b.by_item(b.views) / (b.audience + 1)
    metrics["repeat"] = b.by_item(b.views > 1)
    metrics["delayed"] = b.by_item((b.msg_t - b.begin > 600) & (b.views > 0))
    metrics["message_rate"] = (metrics["contacts"] + 0.5) / (b.audience + 15)
    metrics["save_rate"] = (metrics["saves"] + 1) / (b.audience + 10)
    metrics["day_rate"] = (metrics["messages24"] + 0.5) / (metrics["buyers24"] + 12)
    metrics["hot"] = (metrics["buyers6"] + 1) / (metrics["buyers72"] + 6)
    metrics["trend"] = (metrics["buyers24"] + 1) / (metrics["buyers168"] + 6)
    metrics["events24"] = np.bincount(b.i[t <= DAY], minlength=b.size)
    metrics["events6"] = np.bincount(b.i[t <= 6 * HOUR], minlength=b.size)
    return metrics


def personal_features(b, q, i):
    dest = q.astype(np.int64) * b.size + i
    row, seen = lookup(b.pair_key, dest)
    pair = b.pair[row]
    a = b.focus[q]
    # отличаем отсутствующие действия от нулевого числа просмотров
    def known(values):
        return np.where(seen, values, np.nan)
    age = b.age[pair]
    views = b.views[pair]
    fav_age = (b.cut - b.fav_t[pair]) / HOUR
    f = {
        "seen": seen, "views": known(views), "favorite": known(b.fav[pair]),
        "hours_ago": known(age), "span": known((b.last[pair] - b.begin[pair]) / HOUR),
        "fav_age": known(np.where(b.fav[pair], fav_age, np.nan)),
        "after_save": known((b.last[pair] > b.fav_t[pair]) & b.fav[pair]),
        "anchor_gap": known(np.abs(b.at[q] - b.last[pair])),
        "before_anchor": known(b.last[pair] < b.at[q]),
        "same_second": known(b.last[pair] == b.at[q]),
        "anchor_age": (b.cut - b.at[q]) / HOUR, "anchor_views": b.views[a],
        "anchor_saved": b.fav[a], "anchor_contact": b.msg[a],
        "same_place": b.loc[i] == b.loc[b.anchor[q]],
        "anchor_audience": b.audience[b.anchor[q]],
    }
    p = b.pair
    qr = b.qrow
    def group(values):
        return np.bincount(qr, weights=values, minlength=b.n)[q]
    f.update({
        "group_size": b.length[b.user[q]], "group_msgs": group(b.msg[p]),
        "group_saves": group(b.fav[p]), "group_views": group(b.views[p]),
        "group_recent": group(b.age[p] <= 6), "group_fresh": group(b.age[p] <= 1),
        "group_contact_day": group(b.msg_t[p] >= b.cut - DAY),
        "group_affinity": group(b.audience[b.item[p]]) / b.length[b.user[q]],
    })
    latest = np.maximum.reduceat(b.last[p], np.r_[0, np.cumsum(b.length[b.user])[:-1]])
    f["since_last"] = known((latest[q] - b.last[pair]) / HOUR)
    f["view_share"] = known(views / (1 + f["group_views"]))
    for hours in (1, 6, 24, 168):
        cnt = b.count((b.t >= b.cut - HOUR * hours) & (b.k == 0))
        f[f"views{hours}"] = known(cnt[pair])
    order = np.lexsort((b.item[p], -b.last[p], qr))
    position = np.empty(len(p), dtype=np.int32)
    position[order] = np.arange(len(p)) - np.repeat(np.r_[0, np.cumsum(b.length[b.user])[:-1]], b.length[b.user]) + 1
    f["position"] = known(position[row])
    # интерес к местности оценивается по всем действиям, включая прошлые сообщения
    codes = (qr.astype(np.int64) << 32) + b.loc[b.item[p]]
    locs, inv = np.unique(codes, return_inverse=True)
    idx, exists = lookup(locs, (q.astype(np.int64) << 32) + b.loc[i])
    for name, weights in [("local_views", b.views[p]), ("local_saves", b.fav[p]),
                          ("local_contacts", b.msg[p]), ("local_recent", b.age[p] <= 6)]:
        f[name] = np.where(exists, np.bincount(inv, weights)[idx], 0)
    f["local_share"] = f["local_views"] / (1 + f["group_views"])
    f["other_local"] = f["local_views"] - np.where(seen, views, 0)
    return f


def features(b, pool):
    q, i = pool["q"].to_numpy(), pool["i"].to_numpy()
    assert np.array_equal(b.requests["qid"].to_numpy()[q], pool["qid"].to_numpy())
    assert np.array_equal(b.ids[i], pool["item_id"].to_numpy())
    f = personal_features(b, q, i)
    for name, arr in activity(b).items():
        f[name] = arr[i]
    f["affinity"] = np.log1p(f["audience"]) - np.log1p(f["anchor_audience"])
    f["market_size"] = np.bincount(b.market)[b.market[i]]
    extra = pl.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})
    return (pool.drop("q", "i").select(*IDS, pl.exclude(IDS).cast(pl.Float32)).hstack(extra)
            .with_columns((pl.col("shared") / (pl.col("anchor_audience") + 1)).alias("from_anchor"),
                          (pl.col("shared") / (pl.col("audience") + 1)).alias("to_anchor")))


def feature_path(day):
    return ROOT / f"features{day}.parquet"


def build(day):
    start = perf_counter()
    data = by_part(day)
    q = queries(day)
    path = feature_path(day)
    if path.exists():
        print("cached", path, flush=True)
        return
    pieces = []
    for part, subset in sorted(data.items()):
        b = Block(day, part, subset)
        path_pool = cached(day, part)
        pool = pl.read_parquet(path_pool) if path_pool.exists() else build_pool(b)
        piece = features(b, pool)
        pieces.append(piece)
        del b, pool
        if part % 16 == 0:
            print(day, part, round(perf_counter() - start, 1), flush=True)
    frame = tagged(pl.concat(pieces), q).sort(IDS)
    print(day, frame.shape, frame["label"].sum(), round(perf_counter() - start, 1), flush=True)
    frame.write_parquet(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="+")
    for d in parser.parse_args().days:
        if d <= 0:
            raise ValueError("Для выгрузки используйте отдельный скрипт")
        build(d)
