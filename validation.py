import polars as pl

from config import REQUEST_WINDOW, TARGET_WINDOW


def split_history(history: pl.LazyFrame, cutoff: int) -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    time = pl.col("event_time_offset_us")
    event = pl.col("event_type")

    train_history = (
        history.filter(
            time < cutoff
        )
    )

    val_views = (
        history.filter(
            (event == "view") & 
            (
                time.is_between(
                    cutoff - REQUEST_WINDOW,
                    cutoff,
                    closed="left"
                )
            )
        )
    )

    val_messages = (
        history.filter(
            (event == "first_text_message") &
            (
                time.is_between(
                    cutoff,
                    cutoff + TARGET_WINDOW,
                    closed="left"
                )
            )
        )
    )

    return train_history, val_views, val_messages


def build_val_requests(val_views: pl.LazyFrame, catalog: pl.LazyFrame) -> pl.LazyFrame:
    val_requests = (
        val_views.group_by(["user_id", "item_id"]).agg(
            pl.col("event_time_offset_us").max().alias("anchor_view_offset_us")
        ).join(catalog, on="item_id", how="inner")
    ).filter(pl.col("region_id").is_not_null())

    val_requests = val_requests.rename({"item_id": "anchor_item_id"})
    val_requests = (
        val_requests.with_columns(
            pl.format("val_{}_{}", pl.col("user_id"), pl.col("anchor_item_id")).alias("request_id")
        )
    ).select(
        "request_id",
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us"
    )

    return val_requests


def build_val_target(
        val_requests: pl.LazyFrame, 
        val_messages: pl.LazyFrame, 
        train_history: pl.LazyFrame, 
        catalog: pl.LazyFrame) -> pl.LazyFrame:
    
    catalog_columns = (
        catalog.select(
            pl.col("item_id"),
            pl.col("microcat_id"),
            pl.col("region_id")
        )
    )

    val_messages = (
        val_messages
        .select(pl.col("user_id"), pl.col("item_id"))
        .join(train_history.filter(pl.col("event_type") == "first_text_message"), on=["user_id", "item_id"], how="anti")
        .join(catalog_columns, on="item_id", how="inner")
    ).unique(subset=["user_id", "item_id"], keep="first")

    val_requests = (
        val_requests
        .join(catalog_columns, left_on="anchor_item_id", right_on="item_id", how="inner")
    )

    val_target = (
        val_requests
        .join(val_messages, on=["user_id", "microcat_id", "region_id"], how="inner")
    ).filter(pl.col("item_id") != pl.col("anchor_item_id"))

    return val_target.select("request_id", "item_id").unique()


def main():
    from data import history, catalog
    from config import VAL_CUTOFF

    train_history, val_views, val_messages = split_history(history, VAL_CUTOFF)

    val_requests = build_val_requests(val_views, catalog)
    print(build_val_target(val_requests, val_messages, train_history, catalog).head(10).collect())

if __name__ == "__main__":
    main()