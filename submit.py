from pathlib import Path

import polars as pl

from candidates import build_popularity, generate_popular_candidates
from data import catalog, history, requests


def main():
    # для тестовых запросов используем всю доступную историю
    popularity = build_popularity(history, catalog)
    candidates = generate_popular_candidates(
        requests, popularity, history, catalog, k=10
    )
    predictions = candidates.group_by("request_id").agg(
        pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids")
    )
    answer = (
        requests.select("request_id")
        .join(predictions, on="request_id", how="left", maintain_order="left")
        .with_columns(pl.col("item_ids").fill_null(""))
        .collect(engine="streaming")
    )
    # дополняем короткие списки доступными объявлениями без просмотров
    short = answer.filter(pl.col("item_ids").str.count_matches(r"-?\d+") < 10)
    if short.height:
        keys = ["user_id", "item_id"]
        groups = ["microcat_id", "region_id"]
        items = catalog.select("item_id", *groups)
        messages = history.filter(pl.col("event_type") == "first_text_message").select(keys)
        existing = short.select(
            "request_id", pl.col("item_ids").str.split(" ").alias("item_id")
        ).explode("item_id").with_columns(pl.col("item_id").cast(pl.Int32, strict=False))
        extra = (
            requests.join(short.lazy(), on="request_id", how="semi")
            .join(items, left_on="anchor_item_id", right_on="item_id")
            .join(items, on=groups)
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(messages, on=keys, how="anti")
            .join(existing.lazy(), on=["request_id", "item_id"], how="anti")
            .group_by("request_id")
            .agg(pl.col("item_id").sort().head(10).cast(pl.String).alias("extra"))
            .collect(engine="streaming")
        )
        answer = (
            answer.join(extra, on="request_id", how="left", maintain_order="left")
            .select("request_id", pl.concat_str(
                "item_ids", pl.col("extra").list.join(" "), separator=" ", ignore_nulls=True
            ).str.strip_chars().str.split(" ").list.head(10).list.join(" ").alias("item_ids"))
        )

    content = answer.write_csv(quote_style="necessary", line_terminator=chr(10)).encode("utf-8")
    if len(content) > 5_000_000:
        raise ValueError("Размер файла превышает 5 МБ")
    output = Path(__file__).with_name("answer.csv")
    output.write_bytes(content)
    print(answer.shape, len(content), answer["item_ids"].str.count_matches(r"-?\d+").value_counts().rows())


if __name__ == "__main__":
    main()

