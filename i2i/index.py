"""подготовка независимых блоков каталога и событий для расчёта похожих объявлений"""

import numpy as np
import polars as pl

from i2i.data import history, catalog
from i2i.queries import MARKET, ROOT, queries

INDEX = ROOT / "index"
PARTS = 48
SECOND = 1_000_000


def index():
    INDEX.mkdir(parents=True, exist_ok=True)
    table = catalog.drop_nulls(["region_id"]).sort([*MARKET, "item_id"]).collect()
    load = history.group_by(MARKET).len().collect()
    sizes = (table.group_by(MARKET).len(name="items").join(load, on=MARKET, how="left")
             .fill_null(0).with_columns((pl.col("len") + pl.col("items")).alias("cost"))
             .sort(["cost", *MARKET], descending=[True, False, False]))
    total = np.zeros(PARTS, dtype=np.int64)
    parts = []
    for cost in sizes["cost"]:
        part = int(total.argmin())
        parts.append(part)
        total[part] += cost
    groups = sizes.select(MARKET).with_columns(pl.Series("part", parts, dtype=pl.Int32))
    table = table.join(groups, on=MARKET).sort(["part", *MARKET, "item_id"])
    # индексы объявлений и рынков локальны для блока
    lookup = []
    for part in range(PARTS):
        sub = table.filter(pl.col("part") == part)
        markets = sub.select(MARKET).unique(maintain_order=True).with_row_index("m")
        sub = sub.join(markets, on=MARKET, maintain_order="left").with_row_index("i")
        sub = sub.with_columns(pl.col("m", "i").cast(pl.Int32))
        sub.select("item_id", "location_id", "m").write_parquet(INDEX / f"items{part}.parquet")
        lookup.append(sub.select("item_id", "part", "i"))
    mapping = pl.concat(lookup).rechunk()
    del table, lookup
    groups.write_parquet(INDEX / "groups.parquet")
    print("catalog", mapping.height, flush=True)
    # сохраняем секунды без потери точности и кодируем типы событий
    time = pl.col("event_time_offset_us")
    event = pl.col("event_type")
    for week in range(4):
        batch = (
            history.filter(time.is_between(-(week + 1) * 604800 * SECOND, -week * 604800 * SECOND,
                                           closed="left"))
            .select(pl.col("user_id").alias("u"), "item_id", (time // SECOND).cast(pl.Int32).alias("t"),
                    ((event == "favorite").cast(pl.UInt8)
                     + 2 * (event == "first_text_message").cast(pl.UInt8)).alias("k"))
            .join(mapping.lazy(), on="item_id").select("part", "u", "i", "t", "k")
            .collect(engine="streaming")
        )
        for (part,), block in batch.partition_by("part", as_dict=True, include_key=False).items():
            block.write_parquet(INDEX / f"week{week}_{part}.parquet", compression="lz4")
        print("week", week, batch.height, flush=True)
        del batch, block
    for part in range(PARTS):
        events = pl.concat([pl.read_parquet(INDEX / f"week{w}_{part}.parquet") for w in range(4)])
        events.sort(["u", "i", "t", "k"]).write_parquet(INDEX / f"events{part}.parquet", compression="lz4")
        for w in range(4):
            (INDEX / f"week{w}_{part}.parquet").unlink()
    print("index ready", flush=True)


def by_part(day):
    groups = pl.read_parquet(INDEX / "groups.parquet")
    q = queries(day).join(groups, on=MARKET, validate="m:1")
    assert q.height == queries(day).height
    return {int(k[0]): v.sort("qid") for k, v in q.partition_by("part", as_dict=True).items()}


if __name__ == "__main__":
    index()
