from time import perf_counter

import polars as pl

from candidates import build_popularity, generate_popular_candidates
from config import VAL_CUTOFF
from data import catalog, history
from metrics import evaluate
from validation import build_val_requests, build_val_target, split_history


def main():
    start = perf_counter()
    train_history, val_views, val_messages = split_history(history, VAL_CUTOFF)

    # Reuse the same requests and targets across both branches of the query.
    val_requests = build_val_requests(val_views, catalog).collect(engine="streaming").lazy()
    val_target = build_val_target(
        val_requests, val_messages, train_history, catalog
    ).collect(engine="streaming").lazy()

    eval_requests = val_requests.join(val_target, on="request_id", how="semi")
    popularity = build_popularity(train_history, catalog)
    candidates = generate_popular_candidates(
        eval_requests, popularity, train_history, catalog, k=100
    )

    # The candidate generator already orders each request by popularity.
    predictions = candidates.group_by("request_id").agg(
        pl.col("item_id").alias("predictions")
    )
    targets = val_target.group_by("request_id").agg(
        pl.col("item_id").alias("relevant")
    )
    evaluation = targets.join(
        predictions, on="request_id", how="left"
    ).collect(engine="streaming")

    scores = evaluate(evaluation)
    print("Model: Popularity Baseline")
    print(f"Evaluation requests: {evaluation.height}")
    print(f"Empty predictions: {evaluation['predictions'].null_count()}")
    for name, score in scores.items():
        print(f"{name}: {score:.8f}")
    print(f"Execution time: {perf_counter() - start:.2f} sec")


if __name__ == "__main__":
    main()


# def stats(df: pl.LazyFrame) -> pl.LazyFrame:
#     df_stats = df.select(
#         pl.len().alias("n_rows"),
#         pl.col("user_id").n_unique().alias("n_unique_user_id"),
#         pl.col("item_id").n_unique().alias("n_unique_item_id"),
#         (time.min() / US_PER_HOUR).alias("min_event_time_offset_h"),
#         (time.max() / US_PER_HOUR).alias("max_event_time_offset_h")
#     )

#     return df_stats


# Previous validation experiments
    # train_history, val_views, val_messages = split_history(
    #     history,
    #     VAL_CUTOFF
    # )

    # print(stats(train_history).collect())
    # print(stats(val_views).collect())
    # print(stats(val_messages).collect())

    # print(
    #     requests_extra.select(
    #         pl.len().alias("total_rows"),
    #         pl.struct(["user_id", "anchor_item_id"])
    #         .n_unique()
    #         .alias("unique_pairs")
    #     ).collect()
    # )

    # test_views = (
    #     history.filter(
    #         (pl.col("event_type") == "view") 
    #         & (time.is_between(
    #             -REQUEST_WINDOW,
    #             0,
    #             closed="left"
    #         ))
    #     )
    # )

    # print(
    #     test_views.select(
    #         pl.len().alias("n_rows"),
    #         pl.col("user_id").n_unique().alias("n_unique_user_id"),
    #         pl.col("item_id").n_unique().alias("n_unique_item_id"),
    #         pl.struct(["user_id", "item_id"])
    #         .n_unique()
    #         .alias("unique_pairs")
    #     ).collect()
    # )

    # test_views = (
    #     test_views.group_by(["user_id", "item_id"]).agg(
    #         time.min().alias("min_event_time_offset_us"),
    #         time.max().alias("max_event_time_offset_us")
    #     ).rename(
    #         {"item_id": "anchor_item_id"}
    #     )
    # )

    # requests_extra_left = requests_extra.join(test_views, on=["user_id", "anchor_item_id"], how="left")

    # print(
    #     requests_extra_left.select(
    #         pl.len().alias("total_requests"),
    #         (pl.col("anchor_view_offset_us") == pl.col("min_event_time_offset_us")).sum().alias("anchor_equal_min"),
    #         (pl.col("anchor_view_offset_us") == pl.col("max_event_time_offset_us")).sum().alias("anchor_equal_max"),
    #         pl.col("min_event_time_offset_us").null_count().alias("missing_in_history")
    #     ).collect()
    # )

    # test_views = test_views.join(
    #     catalog,
    #     left_on="anchor_item_id",
    #     right_on="item_id",
    #     how="inner"
    # )

    # print(
    #     test_views.select(
    #         pl.len().alias("count")
    #     ).collect()
    # )

    # test_views = (
    #     test_views
    #     .filter(
    #         pl.col("region_id").is_not_null()
    #     )
    # )

    # print(
    #     test_views.select(
    #         pl.len().alias("count")
    #     ).collect()
    # )

    # unique_table = (
    #     history
    #     .filter(pl.col("event_type") == "first_text_message")
    #     .select("user_id", pl.col("item_id").alias("anchor_item_id"))
    #     .unique()
    # )

    # print(
    #     test_views.join(
    #         unique_table, 
    #         on=["user_id", "anchor_item_id"],
    #         how="anti"
    #     )
    #     .select(
    #     pl.len().alias("count")
    #     ).collect()
    # )
