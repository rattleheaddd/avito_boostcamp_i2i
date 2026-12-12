import polars as pl


def build_popularity(train_history: pl.LazyFrame, catalog: pl.LazyFrame) -> pl.LazyFrame:
    train_history = (
        train_history
        .filter(
            pl.col("event_type") == "view", 
        )
    )

    n_viewers = (
        train_history.group_by("item_id")
        .agg(
            pl.col("user_id").n_unique().alias("unique_viewers")
        )
    )

    n_viewers = (
        n_viewers
        .join(catalog, on="item_id", how="inner")
    ).select(
        "microcat_id", 
        "region_id", 
        "item_id", 
        "unique_viewers").filter(pl.col("region_id").is_not_null())

    n_viewers = n_viewers.sort(["microcat_id", "region_id", "unique_viewers", "item_id"], descending=[False, False, True, False])

    return n_viewers


def generate_popular_candidates(
    requests: pl.LazyFrame,
    popularity: pl.LazyFrame,
    train_history: pl.LazyFrame,
    catalog: pl.LazyFrame,
    k: int = 100
) -> pl.LazyFrame:
    
    popular_items = (
        popularity.group_by(["microcat_id", "region_id"]).head(150)
    )

    requests_with_meta = (
        requests
        .join(catalog, left_on="anchor_item_id", right_on="item_id", how="inner")
    )

    candidates = (
        requests_with_meta
        .join(popular_items, on=["microcat_id", "region_id"], how="inner")
    ).filter(pl.col("item_id") != pl.col("anchor_item_id"))

    messaged_items = (
        train_history
        .filter(pl.col("event_type") == "first_text_message")
    ).select(
        pl.col("user_id"),
        pl.col("item_id")
    ).unique()

    candidates = (
        candidates
        .join(
            messaged_items,
            on=["user_id", "item_id"],
            how="anti"
        )
        .sort(
            ["request_id", "unique_viewers", "item_id"],
            descending=[False, True, False]
        )
        .group_by("request_id")
        .head(k)
        .select("request_id", "item_id", "unique_viewers")
    )

    return candidates


def main():
    from validation import build_val_requests, split_history
    from data import catalog, history
    from config import VAL_CUTOFF

    train_history, val_views, val_message = split_history(history, VAL_CUTOFF)
    val_requests = build_val_requests(val_views, catalog)

    popularity = build_popularity(train_history, catalog)

    candidates = generate_popular_candidates(
        requests=val_requests.head(1000),
        popularity=popularity,
        train_history=train_history,
        catalog=catalog,
        k=100
    )

    result = candidates.collect(engine="streaming")

    print(result.shape)
    print(result.head(10))


if __name__ == "__main__":
    main()