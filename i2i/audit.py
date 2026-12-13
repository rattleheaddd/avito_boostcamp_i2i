"""проверка влияния опорного объявления на одном и том же покупателе"""

import argparse

import numpy as np
import polars as pl

from i2i.context import calculate
from i2i.queries import ROOT
from i2i.features import IDS
from i2i.graph import Block, HOUR
from i2i.index import by_part
from i2i.submit import load_fit, top, EXTRA, score_block


def alternative(part, q, count):
    # сравниваем две разные недавно просмотренные карточки в пределах той же группы
    b = Block(0, part, q)
    p = b.pair
    rows = b.qrow
    times = b.latest(b.k == 0)[p]
    mask = ((times >= -6 * HOUR) & (times < b.at[rows]) & (b.item[p] != b.anchor[rows])
            & ~b.msg[p] & ~b.msg[b.focus[rows]])
    other = (pl.DataFrame({"qid": q["qid"].to_numpy()[rows[mask]], "other": b.ids[b.item[p[mask]]],
                           "when": times[mask].astype(np.int64) * 1_000_000})
             .sort(["qid", "when", "other"]).unique("qid", keep="last", maintain_order=True).head(count))
    first = q.join(other, on="qid", maintain_order="left")
    second = first.drop("anchor_item_id", "anchor_view_offset_us").rename(
        {"other": "anchor_item_id", "when": "anchor_view_offset_us"})
    return first.drop("other", "when"), second


def check(part, count):
    path = ROOT / f"submission_{EXTRA}"
    meta, models = load_fit(path)
    first, second = alternative(part, by_part(0)[part], count)
    a = score_block(part, first, meta, models, calculate(0, first))
    b = score_block(part, second, meta, models, calculate(0, second))
    current = top(a, a["score"].to_numpy())
    saved = pl.read_parquet(path / f"predictions{part}.parquet")
    repeated = (first.select("qid", "request_id").join(current, on="qid")
                .join(saved, on="request_id", suffix="_saved").filter(pl.col("predictions").list.len() == 10))
    print("repeatable", (repeated["predictions"] == repeated["predictions_saved"]).sum(), len(repeated))

    # удаляем обе опорные карточки из обоих вариантов до сравнения порядка
    def rank(frame, other):
        exclude = other.select("qid", pl.col("anchor_item_id").alias("item_id"))
        frame = frame.join(exclude, on=IDS, how="anti")
        return top(frame, frame["score"].to_numpy())
    both = rank(a, second).join(rank(b, first), on="qid", suffix="_alt")
    equal, same_first, common = [], [], []
    for _, x, y in both.iter_rows():
        if len(x) == len(y) == 10:
            equal.append(x == y)
            same_first.append(x[0] == y[0])
            common.append(len(set(x).intersection(y)))
    print("full", len(common), "changed order", len(equal) - sum(equal),
          "changed first", len(same_first) - sum(same_first), "mean overlap", np.mean(common))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--count", type=int, default=200)
    opts = parser.parse_args()
    check(opts.part, opts.count)
