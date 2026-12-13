"""временной срез и разметка релевантных объявлений"""

import polars as pl

from i2i.config import REQUEST_WINDOW, TARGET_WINDOW


def split_history(history: pl.LazyFrame, cutoff: int) -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    time = pl.col("event_time_offset_us")
    event = pl.col("event_type")
    # событие в момент отсечения уже относится к будущему окну
    past = history.filter(time < cutoff)
    views = past.filter(event == "view", time >= cutoff - REQUEST_WINDOW)
    messages = history.filter(
        event == "first_text_message",
        time.is_between(cutoff, cutoff + TARGET_WINDOW, closed="left"),
    )
    return past, views, messages


def build_val_target(
    val_requests: pl.LazyFrame,
    val_messages: pl.LazyFrame,
    train_history: pl.LazyFrame,
    catalog: pl.LazyFrame,
) -> pl.LazyFrame:
    pair = ["user_id", "item_id"]
    market = ["microcat_id", "region_id"]
    items = catalog.select("item_id", *market)
    # прошлые просмотры разрешены, исключаем только предыдущие контакты
    contacts = train_history.filter(pl.col("event_type") == "first_text_message").select(pair)
    targets = (
        val_messages.select(pair)
        .join(contacts, on=pair, how="anti")
        .join(items, on="item_id")
        .unique(subset=pair, keep="first")
    )
    anchors = val_requests.join(items, left_on="anchor_item_id", right_on="item_id")
    return (
        anchors.join(targets, on=["user_id", *market])
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("request_id", "item_id")
        .unique()
    )
