"""контекст покупателя и интервалы между событиями до момента прогноза"""

import argparse

import polars as pl

from i2i.config import US_PER_DAY, US_PER_SECOND
from i2i.data import history
from i2i.queries import queries, ROOT
from i2i.features import IDS, feature_path


def summarize(events, cut):
    uid, item, t = pl.col("user_id"), pl.col("item_id"), pl.col("t")
    view, save, text = (pl.col("kind") == k for k in (0, 1, 2))
    elapsed = (cut - t)
    pairs = ["user_id", "item_id"]
    events = events.sort(["user_id", "t", "item_id", "kind"])
    # время до следующего действия служит косвенной оценкой интереса к карточке
    gap = pl.when(uid == uid.shift(-1)).then(t.shift(-1) - t).otherwise(elapsed)
    prev = pl.when(uid == uid.shift(1)).then(t - t.shift(1))
    events = events.with_columns(
        gap.alias("gap"), prev.alias("prev"),
        (pl.int_range(0, pl.len()).cast(pl.Int32)).alias("step"),
        (pl.when(view).then(t).backward_fill().over("user_id")).alias("next_view"),
    )
    gap, prev = pl.col("gap"), pl.col("prev")
    events = events.with_columns(
        pl.when(view & (prev.fill_null(1) > 0) & (gap > 0)).then(gap.clip(upper_bound=300)).alias("wait"),
        (pl.col("next_view").shift(-1).over("user_id").fill_null(cut) - t).clip(upper_bound=600).alias("read"),
        (t.diff().over(pairs)).alias("repeat_gap"),
    )
    wait = pl.col("wait")
    read = pl.col("read").filter(view)
    user = events.group_by("user_id").agg(
        elapsed.min().alias("user_last"), text.sum().alias("user_text"), save.sum().alias("user_save"),
        view.sum().alias("user_views"), item.n_unique().alias("user_items"),
        (elapsed <= 21600).sum().alias("user_six"),
        (elapsed <= 3600).sum().alias("user_hour"),
        (view & (elapsed <= 300)).sum().alias("user_five_min"),
        (text & (elapsed <= 86400)).sum().alias("user_msg_day"),
        (save & (elapsed <= 86400)).sum().alias("user_save_day"),
        (elapsed.filter(text).min()).alias("user_text_age"),
        wait.median().alias("user_median"), wait.mean().alias("user_mean"),
        pl.col("step").max().alias("last_step"),
    )
    ui = events.group_by(pairs).agg(
        wait.filter(view).last().alias("wait_last"), wait.filter(view).first().alias("wait_first"),
        wait.max().alias("wait_max"), wait.sum().alias("wait_sum"), wait.mean().alias("wait_mean"),
        read.last().alias("read_last"), read.max().alias("read_max"),
        read.sum().alias("read_sum"), read.mean().alias("read_mean"),
        (read >= 30).sum().alias("read_long"),
        prev.filter(view).last().alias("prev_gap"),
        (gap.filter(view) == 0).sum().alias("instant"),
        (pl.col("repeat_gap") > 1800).sum().alias("returns"),
        pl.col("repeat_gap").last().alias("last_repeat_gap"),
        (elapsed // 86400).n_unique().alias("active_days"),
        elapsed.filter(view).min().alias("last_view_age"),
        elapsed.filter(view).max().alias("first_view_age"),
        pl.col("step").max().alias("ui_step"),
    )
    return user, ui


def calculate(day, sample):
    cut = -day * US_PER_DAY
    event, time = pl.col("event_type"), pl.col("event_time_offset_us")
    events = (
        history.filter(time < cut).join(sample.select("user_id").unique().lazy(), on="user_id", how="semi")
        .select("user_id", "item_id", (time // US_PER_SECOND).cast(pl.Int32).alias("t"),
                ((event == "favorite").cast(pl.Int8) + 2 * (event == "first_text_message").cast(pl.Int8)).alias("kind"))
        .collect(engine="streaming")
    )
    users, ui = summarize(events, cut // US_PER_SECOND)
    anchors = (sample.select("qid", "user_id", "anchor_item_id")
               .join(users, on="user_id")
               .join(ui.select("user_id", "item_id", pl.col("wait_last").alias("anchor_wait"),
                               pl.col("ui_step").alias("anchor_step")),
                     left_on=["user_id", "anchor_item_id"], right_on=["user_id", "item_id"])
               .with_columns((pl.col("last_step") - pl.col("anchor_step")).alias("after_anchor"),
                             (pl.col("user_text") / (pl.col("user_items") + 1)).alias("user_rate"))
               .drop("anchor_item_id"))
    assert anchors.height == sample.height
    per_item = (ui.join(users.select("user_id", "user_median", "user_mean", "last_step"), on="user_id")
                .with_columns((pl.col("last_step") - pl.col("ui_step")).alias("steps_ago"),
                              (pl.col("wait_max") / (pl.col("user_median") + 1)).alias("wait_ratio"),
                              (pl.col("wait_sum") / (pl.col("user_mean") + 1)).alias("read_ratio"))
                .drop("ui_step", "last_step", "user_median", "user_mean"))
    return (anchors.drop("last_step", "anchor_step").select("qid", "user_id",
                                                          pl.exclude("qid", "user_id").cast(pl.Float32)),
            per_item.select("user_id", "item_id", pl.exclude("user_id", "item_id").cast(pl.Float32)))


def context(day):
    directory = ROOT / f"context{day}"
    directory.mkdir(parents=True, exist_ok=True)
    sample = queries(day)
    n = 10 if day == 0 else 1
    for part in range(n):
        if not (directory / f"ui{part}.parquet").exists():
            subset = sample.filter(pl.col("user_id").hash(seed=123) % n == part)
            anchors, ui = calculate(day, subset)
            anchors.write_parquet(directory / f"query{part}.parquet")
            ui.write_parquet(directory / f"ui{part}.parquet")
            print(day, part, anchors.height, ui.height, flush=True)
    return pl.scan_parquet(directory / "query*.parquet"), pl.scan_parquet(directory / "ui*.parquet")


def attach(frame, anchors, ui):
    return (frame.join(anchors, on="qid", how="left", maintain_order="left")
            .join(ui, on=["user_id", "item_id"], how="left", maintain_order="left").drop("user_id"))


def load(day):
    return attach(pl.scan_parquet(feature_path(day)), *context(day))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="+")
    for d in parser.parse_args().days:
        context(d)
