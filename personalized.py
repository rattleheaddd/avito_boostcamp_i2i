import polars as pl

from candidates import build_popularity
from covisitation import build_neighbors
from config import US_PER_HOUR

GROUP = ["microcat_id", "region_id"]
USER_GROUP = ["user_id", *GROUP]


def build_user_history(train_history, catalog, requests, cutoff):
    # учитываем только пользователей из текущей выборки
    event = pl.col("event_type")
    age = (cutoff - pl.col("last_event_time")) / US_PER_HOUR
    return (
        train_history.join(requests.select("user_id").unique(), on="user_id", how="semi")
        .group_by("user_id", "item_id")
        .agg(
            (event == "view").sum().alias("views"),
            (event == "favorite").any().alias("favorite"),
            (event == "first_text_message").any().alias("messaged"),
            pl.col("event_time_offset_us").max().alias("last_event_time"),
        )
        .join(catalog.select("item_id", *GROUP), on="item_id")
        .with_columns(age.alias("hours_ago"))
        .with_columns(
            (
                ((pl.col("views") + 1).log() + 4.0 * pl.col("favorite").cast(pl.Float64))
                / (0.25 + pl.col("hours_ago")).pow(0.35)
            ).alias("history_score")
        )
    )


def recommend(requests, train_history, catalog, cutoff, k, use_neighbors=True):
    if k < 1:
        raise ValueError("k должен быть положительным")
    # группируем запросы до соединения, чтобы не размножать историю покупателя
    queries = (
        requests.join(catalog.select("item_id", *GROUP), left_on="anchor_item_id", right_on="item_id")
        .group_by(USER_GROUP)
        .agg("request_id", "anchor_item_id")
        .collect(engine="streaming")
    )
    interactions = (
        build_user_history(train_history, catalog, requests, cutoff)
        .join(queries.lazy().select(USER_GROUP), on=USER_GROUP, how="semi")
        .select(*USER_GROUP, "item_id", "messaged", "history_score")
        .collect(engine="streaming")
    )
    # оставляем один запасной вариант на случай исключения исходного объявления
    personal = (
        interactions.filter(~pl.col("messaged"))
        .group_by(USER_GROUP)
        .agg(pl.col("item_id").sort_by(
            ["history_score", "item_id"], descending=[True, False]
        ).head(k + 1).alias("personal"))
    )
    blocked = (
        interactions.filter(pl.col("messaged"))
        .group_by(USER_GROUP).agg(pl.col("item_id").alias("blocked"))
    )
    del interactions
    queries = queries.join(personal, on=USER_GROUP, how="left").join(blocked, on=USER_GROUP, how="left")
    del personal, blocked

    # запаса хватит даже при исключении всех предыдущих контактов и самого anchor
    reserve = k + 1 + (queries["blocked"].list.len().max() or 0)
    popularity = build_popularity(train_history, catalog)
    pools = (
        catalog.select("item_id", *GROUP).drop_nulls()
        .join(popularity.select("item_id", "unique_viewers"), on="item_id", how="left")
        .with_columns(pl.col("unique_viewers").fill_null(0))
        .group_by(GROUP)
        .agg(pl.col("item_id").sort_by(
            ["unique_viewers", "item_id"], descending=[True, False]
        ).head(reserve).alias("pool"))
        .collect(engine="streaming")
    )
    popular = {(cat, region): items for cat, region, items in pools.iter_rows()}
    neighbors = {}
    if use_neighbors:
        neighbors = dict(build_neighbors(train_history, catalog, requests, cutoff).iter_rows())

    ids, lists = [], []
    for row in queries.iter_rows(named=True):
        personal_items = row["personal"] or []
        blocked_items = set(row["blocked"] or [])
        pool = popular.get((row["microcat_id"], row["region_id"]), [])
        for request_id, anchor in zip(row["request_id"], row["anchor_item_id"]):
            ranked = [item for item in personal_items if item != anchor][:k]
            if len(ranked) < k:
                # сначала добавляем соседей, затем заполняем остаток популярными объявлениями
                excluded = blocked_items.union(ranked, [anchor])
                for source in (neighbors.get(anchor, []), pool):
                    for item in source:
                        if item not in excluded:
                            ranked.append(item)
                            excluded.add(item)
                            if len(ranked) == k:
                                break
                    if len(ranked) == k:
                        break
            ids.append(request_id)
            lists.append(ranked)
    return pl.DataFrame(
        {"request_id": ids, "predictions": lists},
        schema={"request_id": pl.String, "predictions": pl.List(pl.Int32)},
    )

