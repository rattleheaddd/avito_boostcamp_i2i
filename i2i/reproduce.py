"""повторное получение ответа для Stepik из исходных данных и фиксированных весов"""

from hashlib import sha256
from pathlib import Path

import polars as pl

from i2i.answers import save_answers
from i2i.context import calculate
from i2i.data import catalog, requests
from i2i.index import INDEX, PARTS, index
from i2i.queries import MARKET, ROOT
from i2i.submit import load_fit, complete, top, score_block

WEIGHTS = Path(__file__).resolve().parents[1] / "models"
EXPECTED = "540960abe4def8a51259421cdcb9cbde550874c723e87784a8f9fa3df33f9081"


def reproduce():
    if not all((INDEX / f"events{i}.parquet").exists() for i in range(PARTS)):
        index()
    meta, models = load_fit(WEIGHTS)
    groups = pl.read_parquet(INDEX / "groups.parquet")
    sample = (requests.join(catalog, left_on="anchor_item_id", right_on="item_id")
              .collect().join(groups, on=MARKET).sort("user_id", *MARKET)
              .with_row_index("qid").with_columns(pl.col("qid").cast(pl.Int32)))
    # контекст считаем один раз по всей истории, а граф строим отдельно для каждого блока
    anchors, ui = calculate(0, sample)
    outputs = []
    for (part,), q in sample.partition_by("part", as_dict=True).items():
        users = q.select("user_id").unique()
        ctx = (anchors.join(q.select("qid"), on="qid", how="semi"),
               ui.join(users, on="user_id", how="semi"))
        scored = score_block(part, q, meta, models, ctx)
        outputs.append(complete(part, q, top(scored, scored["score"].to_numpy())))
        print(len(outputs), "/", PARTS, flush=True)
    out = ROOT / "reproduced"
    out.mkdir(exist_ok=True, parents=True)
    save_answers(pl.concat(outputs), out, stepik_only=True)
    file = out / "answer.csv"
    # контрольная сумма проверяет результат после записи и не участвует в прогнозе
    digest = sha256(file.read_bytes()).hexdigest()
    print(file, digest)
    if digest != EXPECTED:
        raise ValueError("Контрольная сумма отличается от отправленного ответа")


if __name__ == "__main__":
    reproduce()
