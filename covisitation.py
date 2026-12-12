import polars as pl

from config import US_PER_HOUR


def build_neighbors(train_history, catalog, requests, cutoff):
    # берём просмотры за трое суток и упорядочиваем события каждого покупателя
    recent = (
        train_history.filter(
            (pl.col("event_type") == "view")
            & pl.col("event_time_offset_us").is_between(
                cutoff - 72 * US_PER_HOUR, cutoff, closed="left"
            )
        )
        .select("user_id", "event_time_offset_us", "item_id")
        .sort("user_id", "event_time_offset_us", "item_id")
        .collect(engine="streaming")
    )
    anchors = requests.select("anchor_item_id").unique().collect()
    edges = []
    for step in (1, 2, 3):
        # связываем соседние просмотры одного покупателя в пределах получаса
        pairs = (
            recent.select(
                "user_id", "item_id",
                pl.col("item_id").shift(step).alias("other"),
                (pl.col("user_id") == pl.col("user_id").shift(step)).alias("same_user"),
                pl.col("event_time_offset_us").diff(step).alias("gap"),
            )
            .filter(pl.col("same_user"), pl.col("gap") <= US_PER_HOUR // 2,
                    pl.col("item_id") != pl.col("other"))
        )
        for left, right in [("item_id", "other"), ("other", "item_id")]:
            edges.append(
                pairs.select("user_id", pl.col(left).alias("anchor_item_id"),
                             pl.col(right).alias("item_id"))
                .join(anchors, on="anchor_item_id", how="semi")
            )
    del recent, pairs
    # каждый покупатель даёт паре объявлений один голос
    links = (
        pl.concat(edges).unique()
        .group_by("anchor_item_id", "item_id").len(name="votes")
        .filter(pl.col("votes") >= 2)
    )
    del edges
    groups = ["microcat_id", "region_id"]
    items = catalog.select("item_id", *groups)
    return (
        links.lazy()
        .join(items, on="item_id")
        .join(items.rename({"item_id": "anchor_item_id"}), on=["anchor_item_id", *groups], how="semi")
        .group_by("anchor_item_id")
        .agg(pl.col("item_id").sort_by(["votes", "item_id"], descending=[True, False]).head(150).alias("neighbors"))
        .collect(engine="streaming")
    )

