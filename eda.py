import polars as pl
from config import US_PER_DAY, US_PER_HOUR, US_PER_MINUTE
from data import catalog, history, requests, requests_extra


def main():
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_rows(-1)

    datasets = {
        "catalog": catalog,
        "history": history,
        "requests": requests,
        "requests_extra": requests_extra
    }

    for name, df in datasets.items():
        print(f"\n{'=' * 60}")
        print(name.upper())
        print('=' * 60)
        print(f"Количество строк: {df.select(pl.len()).collect().item()}")
        print(df.collect_schema())
        print(df.head(5).collect())
        print(df.null_count().collect())

    # print(
    #     history.select(
    #         pl.col("user_id").n_unique(),
    #         pl.col("item_id").n_unique(),
    #         pl.col("microcat_id").n_unique(),
    #         pl.col("region_id").drop_nulls().n_unique(),
    #         pl.col("location_id").n_unique(),
    #         pl.col("event_time_offset_us").min().alias("min_time"),
    #         pl.col("event_time_offset_us").max().alias("max_time"),
    #         (
    #             (pl.col("event_time_offset_us").max() -
    #              pl.col("event_time_offset_us").min()) / US_PER_DAY
    #         ).alias("history_days")
    #     ).collect()
    # )

    # print(
    #     catalog.select(
    #         pl.col("item_id").n_unique(),
    #         pl.col("microcat_id").n_unique(),
    #         pl.col("location_id").n_unique(),
    #         pl.col("region_id").drop_nulls().n_unique()
    #     ).collect()
    # )

    # print(
    #     history.group_by("event_type").agg(
    #         pl.len().alias("count")
    #     ).with_columns(
    #         (pl.col("count") / pl.col("count").sum() * 100)
    #         .round(3)
    #         .alias("percentage")
    #     )
    #     .sort("count", descending=True)
    #     .collect()
    # )

    # def select_requests_lazyframe(df):
    #     print(
    #         df.select(
    #             pl.col("request_id").n_unique(),
    #             pl.col("user_id").n_unique(),
    #             pl.col("anchor_item_id").n_unique(),
    #             (pl.col("anchor_view_offset_us").min() / US_PER_HOUR).alias("min_time_h"),
    #             (pl.col("anchor_view_offset_us").max() / US_PER_HOUR).alias("max_time_h"),
    #             (pl.len() / pl.col("user_id").n_unique()).round(3).alias("avg_requests_per_user")
    #         ).collect()
    #     )

    # select_requests_lazyframe(requests)
    # select_requests_lazyframe(requests_extra)

    # user_stats = history.group_by("user_id").agg(
    #         pl.col("event_type").len().alias("n_event"),
    #         pl.col("item_id").n_unique().alias("n_unique_item")
    #     )
        
    # stats_df = (
    #     user_stats
    #     .select("n_event", "n_unique_item")
    #     .collect()
    #     .describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99])
    #     .transpose(include_header=True, header_name="metric", column_names="statistic")
    # )

    # print(stats_df)

    messages = history.filter(
        pl.col("event_type") == "first_text_message"
    )

    messages = messages.select(
        pl.col("user_id"),
        pl.col("item_id"),
        pl.col("event_type"),
        (pl.col("event_time_offset_us")).alias("message_time")
    )

    first_views = history.filter(
        pl.col("event_type") == "view"
    )

    first_views = first_views.group_by(
        [pl.col("user_id"), pl.col("item_id")]).agg(
            (pl.col("event_time_offset_us").min()).alias("first_view_time")
        )

    messages_w_views = messages.join(
        first_views,
        on=["user_id", "item_id"],
        how="left"
    )

    messages_w_views = messages_w_views.with_columns(
        (pl.col("message_time") > pl.col("first_view_time"))
        .fill_null(False)
        .alias("had_previous_view"),
        (pl.col("message_time") - pl.col("first_view_time")).alias("time_to_message_us")
    )

    messages_time_group = messages_w_views.filter(
            pl.col("had_previous_view") == True).with_columns(
        pl.when(pl.col("time_to_message_us") < US_PER_MINUTE)
        .then(pl.lit("less_1_min"))
        .when(pl.col("time_to_message_us") / US_PER_MINUTE < 5)
        .then(pl.lit("1_to_5_min"))
        .when(pl.col("time_to_message_us") / US_PER_MINUTE < 30)
        .then(pl.lit("5_to_30_min"))
        .when(pl.col("time_to_message_us") / US_PER_HOUR < 1)
        .then(pl.lit("30_to_60_min"))
        .when(pl.col("time_to_message_us") / US_PER_HOUR < 6)
        .then(pl.lit("1_to_6_hours"))
        .when(pl.col("time_to_message_us") / US_PER_DAY < 1)
        .then(pl.lit("6_to_24_hours"))
        .otherwise(pl.lit("24_hours_plus"))
        .alias("time_group")
    )

    time_stats = (
        messages_time_group
        .group_by("time_group")
        .agg(
            pl.len().alias("count")
        )
    )

    time_stats = time_stats.with_columns(
        (pl.col("count") / pl.col("count").sum() * 100)
        .round(3)
        .alias("percentage")
    ).sort("percentage")

    print(time_stats.collect(engine="streaming"))

    print(messages_w_views.head(10).collect())

    print(messages_w_views.select(
        pl.len().alias("total_messages"),
        pl.col("had_previous_view").sum().alias("with_previous_view"),
        (~pl.col("had_previous_view")).sum().alias("without_previous_view"),
        (pl.col("had_previous_view").mean() * 100).alias("had_previous_view_percentage")
    ).head(10).collect())

    message_stats = (
        messages_w_views
        .filter(pl.col("had_previous_view"))
        .select("time_to_message_us")
        .collect()
        .describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99])
        .transpose(include_header=True, header_name="metric", column_names="statistic")
        .drop("count", "null_count", "std")
    )

    print(message_stats)


if __name__ == "__main__":
    main()