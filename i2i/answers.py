from pathlib import Path
import polars as pl
from i2i.data import requests, requests_extra, catalog, history


def save_answers(predictions, output_dir, stepik_only=False):
    answers = {}
    for name, source in [("answer.csv", requests), ("answer_extra.csv", requests_extra)]:
        if stepik_only and name == "answer_extra.csv":
            continue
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
        output = output_dir / name
        temp = output.with_suffix(".csv.tmp")
        temp.write_bytes(content)
        temp.replace(output)


def check(directory):
    results = []
    for name, source in [("answer.csv", requests), ("answer_extra.csv", requests_extra)]:
        path = directory / name
        if name == "answer.csv" and path.stat().st_size > 5_000_000:
            raise ValueError("Превышен лимит размера для Stepik")
        table = pl.read_csv(path).fill_null("")
        if table.columns != ["request_id", "item_ids"] or not table["request_id"].equals(
            source.select("request_id").collect()["request_id"]
        ):
            raise ValueError(f"Заголовок или набор запросов в {name} отличается от исходного")
        results.append(table)
    stepik, extra = results
    if stepik.join(extra, on=stepik.columns, how="anti").height:
        raise ValueError("Общие запросы имеют разные рекомендации")

    groups = ["microcat_id", "region_id"]
    items = catalog.select("item_id", *groups)
    anchors = requests_extra.join(items, left_on="anchor_item_id", right_on="item_id")
    messages = history.filter(pl.col("event_type") == "first_text_message").select("user_id", "item_id")
    rows = extra.filter(pl.col("item_ids") != "").select(
        "request_id", pl.col("item_ids").str.split(" ").alias("item_id")
    ).explode("item_id").with_columns(pl.col("item_id").cast(pl.Int32))
    if rows.unique().height != rows.height or rows.group_by("request_id").len()["len"].max() > 10:
        raise ValueError("Есть дубликаты или слишком длинные выдачи")
    valid = (
        rows.lazy().join(anchors, on="request_id")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(items, on=["item_id", *groups], how="semi")
        .join(messages, on=["user_id", "item_id"], how="anti")
        .select(pl.len()).collect().item()
    )
    if valid != rows.height:
        raise ValueError(f"Недопустимых рекомендаций: {rows.height - valid}")
    # короткая выдача допускается только при нехватке допустимых объявлений
    short = extra.select("request_id", pl.col("item_ids").str.count_matches(r"\S+").alias("returned")).filter(
        pl.col("returned") < 10
    )
    if short.height:
        # материализуем короткие запросы до соединения с каталогом по региону и категории
        sample = requests_extra.join(short.lazy(), on="request_id", how="semi").collect()
        available = (
            sample.lazy().join(items, left_on="anchor_item_id", right_on="item_id")
            .join(items, on=groups)
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(messages, on=["user_id", "item_id"], how="anti")
            .group_by("request_id").len().collect()
        )
        missing = short.join(available, on="request_id", how="left").filter(
            pl.col("returned") != pl.col("len").fill_null(0)
        )
        if missing.height:
            raise ValueError(f"Можно дополнить выдачу для {missing.height} запросов")
    print("Проверено рекомендаций:", valid, "коротких выдач:", short.height)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    check(parser.parse_args().directory)
