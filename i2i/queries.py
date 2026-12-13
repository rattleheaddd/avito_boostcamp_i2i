from pathlib import Path

import polars as pl

from i2i.config import REQUEST_WINDOW, US_PER_DAY
from i2i.data import catalog, history, requests_extra
from i2i.validation import build_val_target, split_history

ROOT = Path(__file__).resolve().parents[1] / "answers" / "i2i"
GROUP = ["user_id", "microcat_id", "region_id"]
MARKET = GROUP[1:]


def latest(views, items):
    # выбираем последний просмотр до соединения с будущими сообщениями
    return (
        views.select("user_id", "item_id", "event_time_offset_us")
        .join(items, on="item_id").drop_nulls(["region_id"])
        .sort([*GROUP, "event_time_offset_us", "item_id"])
        .unique(GROUP, keep="last")
        .rename({"item_id": "anchor_item_id", "event_time_offset_us": "anchor_view_offset_us"})
        .with_columns(pl.format("val_{}_{}", pl.col("user_id"), pl.col("anchor_item_id")).alias("request_id"))
    )


def queries(day):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"queries{day}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    if day == 0:
        sample = requests_extra.join(catalog, left_on="anchor_item_id", right_on="item_id").collect()
    else:
        past, views, messages = split_history(history, -day * US_PER_DAY)
        anchors = latest(views, catalog).collect(engine="streaming")
        targets = (
            build_val_target(anchors.lazy().select("request_id", "user_id", "anchor_item_id"),
                             messages, past, catalog)
            .group_by("request_id").agg(pl.col("item_id").sort().alias("relevant"))
            .collect(engine="streaming")
        )
        sample = anchors.join(targets, on="request_id")
    assert sample.n_unique(GROUP) == sample.height
    sample = sample.sort(GROUP).with_row_index("qid").with_columns(pl.col("qid").cast(pl.Int32))
    sample.write_parquet(path)
    return sample


def check_anchors():
    # при одинаковой секунде организаторы могут иначе разрешать ничьи
    train = history.filter(pl.col("event_type") == "view",
                           pl.col("event_time_offset_us").is_between(-REQUEST_WINDOW, 0, closed="left"))
    ref = queries(0)
    candidates = latest(train, catalog).collect(engine="streaming")
    match = ref.join(candidates, on=GROUP + ["anchor_view_offset_us"])
    assert match.height == ref.height == candidates.height
    print("groups", match.height, "same anchor",
          (match["anchor_item_id"] == match["anchor_item_id_right"]).sum())


if __name__ == "__main__":
    check_anchors()
    for d in range(1, 9):
        sample = queries(d)
        print(d, sample.height, sample["user_id"].n_unique(), sample["relevant"].list.len().mean())
