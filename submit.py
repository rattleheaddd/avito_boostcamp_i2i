from pathlib import Path
from time import perf_counter

import polars as pl

from data import catalog, history, requests, requests_extra
from personalized import recommend


def main():
    start = perf_counter()
    predictions = recommend(requests_extra, history, catalog, cutoff=0, k=10)
    answers = {}
    for name, source in [("answer.csv", requests), ("answer_extra.csv", requests_extra)]:
        table = source.select("request_id").collect().join(
            predictions, on="request_id", how="left", validate="1:1", maintain_order="left"
        )
        if table["predictions"].null_count():
            raise ValueError(f"Пропущены запросы в {name}")
        lengths = table["predictions"].list.len()
        if lengths.max() > 10 or (lengths != table["predictions"].list.n_unique()).any():
            raise ValueError(f"Ошибка в списках рекомендаций в {name}")
        csv = table.select(
            "request_id",
            pl.col("predictions").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"),
        ).write_csv(quote_style="never").encode("utf-8")
        if name == "answer.csv" and len(csv) > 5_000_000:
            raise ValueError("Размер файла превышает 5 МБ")
        answers[name] = csv
        print(name, len(csv), lengths.value_counts().rows())
    for name, content in answers.items():
        output = Path(__file__).with_name(name)
        temp = output.with_suffix(".csv.tmp")
        temp.write_bytes(content)
        temp.replace(output)
    print(f"Время: {perf_counter() - start:.2f} с")


if __name__ == "__main__":
    main()

