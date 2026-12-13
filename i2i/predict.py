"""расчёт признаков для реальных запросов с сохранением по блокам"""

import argparse
from time import perf_counter

import polars as pl

from i2i.context import context
from i2i.queries import ROOT, MARKET, queries
from i2i.features import features, IDS
from i2i.graph import Block
from i2i.index import by_part, INDEX
from i2i.intent import intent
from i2i.pool import build_pool, cached

INFER = ROOT / "inference"


def write(table, path):
    temp = path.with_suffix(".tmp")
    table.write_parquet(temp)
    temp.replace(path)


def prepare_context():
    from i2i.data import catalog
    directory = INFER / "context"
    directory.mkdir(parents=True, exist_ok=True)
    anchors, _ = context(0)
    groups = pl.read_parquet(INDEX / "groups.parquet")
    info = queries(0).join(groups, on=MARKET)
    mapping = catalog.select("item_id", *MARKET).collect()
    write(anchors.drop("user_id").collect(), directory / "queries.parquet")
    for number, path in enumerate(sorted((ROOT / "context0").glob("ui*.parquet"))):
        out = directory / f"events{number}.parquet"
        if out.exists():
            continue
        table = (pl.read_parquet(path).join(mapping, on="item_id")
                 .join(info.select("user_id", *MARKET, "qid", "part"), on=["user_id", *MARKET])
                 .drop("user_id", *MARKET).sort("part"))
        table.write_parquet(out.with_suffix(".tmp"), row_group_size=25000)
        out.with_suffix(".tmp").replace(out)
        print("context", number, len(table), flush=True)


def test_context(part, q):
    directory = INFER / "context"
    anchors = pl.read_parquet(directory / "queries.parquet").join(q.select("qid"), on="qid", how="semi")
    events = (pl.scan_parquet(directory / "events*.parquet")
              .filter(pl.col("part") == part).drop("part").collect())
    return anchors, events


def prepare(part, q, add_walk=False):
    start = perf_counter()
    INFER.mkdir(parents=True, exist_ok=True)
    cached(0, part).parent.mkdir(parents=True, exist_ok=True)
    base = INFER / f"base{part}.parquet"
    extra = INFER / f"intent{part}.parquet"
    indirect = INFER / f"walk{part}.parquet"
    if base.exists() and extra.exists() and (not add_walk or indirect.exists()):
        return
    b = Block(0, part, q)
    path = cached(0, part)
    if path.exists():
        pool = pl.read_parquet(path)
    else:
        pool = build_pool(b)
        write(pool, path)
    print("pool", part, len(q), len(pool), round(perf_counter() - start, 1), flush=True)
    if not extra.exists():
        write(intent(b, pool), extra)
        print("intent", part, round(perf_counter() - start, 1), flush=True)
    if not base.exists():
        write(features(b, pool), base)
        print("features", part, round(perf_counter() - start, 1), flush=True)
    if add_walk and not indirect.exists():
        from i2i.walk import walk
        scores, _ = walk(b, pool)
        write(scores, indirect)
        print("walk", part, round(perf_counter() - start, 1), flush=True)


def feature_chunks(part, q, extra, chunk_size=140000):
    # проверяем соответствие ключей перед горизонтальным объединением признаков
    paths = [INFER / f"base{part}.parquet", INFER / f"intent{part}.parquet"]
    if extra == "rich":
        paths.append(INFER / f"walk{part}.parquet")
    keys = pl.read_parquet(paths[0], columns=IDS)
    for path in paths[1:]:
        if not keys.equals(pl.read_parquet(path, columns=IDS)):
            raise ValueError(f"Разный порядок кандидатов в блоке {part}")
    frames = [pl.scan_parquet(paths[0])] + [pl.scan_parquet(p).drop(IDS) for p in paths[1:]]
    table = pl.concat(frames, how="horizontal")
    anchors, events = test_context(part, q)
    assert len(anchors) == len(q)
    for batch in table.collect_batches(chunk_size=chunk_size):
        yield (batch.join(anchors, on="qid", how="left", validate="m:1", maintain_order="left")
               .join(events, on=IDS, how="left", validate="m:1", maintain_order="left"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--walk", action="store_true")
    parser.add_argument("--parts", type=int, nargs="*")
    args = parser.parse_args()
    if args.context:
        prepare_context()
    by_market = by_part(0)
    for p in sorted(by_market) if args.parts is None else args.parts:
        prepare(p, by_market[p], args.walk)
