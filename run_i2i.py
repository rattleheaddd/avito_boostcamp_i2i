"""воспроизведение расчётов в отдельных процессах с ограничением памяти"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent


def run(script, *args):
    env = dict(os.environ, POLARS_MAX_THREADS="5", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-B", "-u", "-m", script, *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT, env=env, check=True)


def prepare(days):
    from i2i.index import INDEX, PARTS
    if not all((INDEX / f"events{i}.parquet").exists() for i in range(PARTS)):
        run("i2i.index")
    run("i2i.pool", *days)
    run("i2i.features", *days)
    run("i2i.context", *days)
    from i2i.intent import intent_path
    from i2i.walk import walk_path, more_path
    missing = [d for d in days if not intent_path(d).exists()]
    if missing:
        run("i2i.intent", *missing)
    missing = [d for d in days if not walk_path(d).exists() or not more_path(d).exists()]
    if missing:
        run("i2i.walk", *missing)


def validate():
    from i2i.queries import check_anchors
    check_anchors()
    run("i2i.models", "--variants", "base", "item", "session", "anchor", "multi", "combined",
        "no_graph", "all")
    for extra in ("context", "intent", "full", "rich", "aug"):
        run("i2i.models", "--extra", extra)
    for older in (False, True):
        days = [8, 7, 6, 5] if older else [8, 7, 6, 5, 4, 3]
        valid = [4, 3] if older else [2, 1]
        if older:
            run("i2i.models", "--train", *days, "--valid", *valid, "--variants", "base", "--fraction", "0.105")
        options = ["--train", *days, "--valid", *valid, "--extra", "rich"]
        run("i2i.models", *options, "--fraction", "0.105", "--models", "lgb", "cat", "rank")
        run("i2i.tune", *options)
        run("i2i.compare", *(["--older"] if older else []))
    run("i2i.report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="воспроизвести локальное сравнение моделей")
    mode.add_argument("--check", action="store_true", help="проверить готовые ответы в корне без обучения")
    mode.add_argument("--full", action="store_true", help="обучить модели и рассчитать оба CSV")
    args = parser.parse_args()
    run("unittest", "discover", "-s", "tests")
    if args.check:
        run("i2i.answers")
    elif args.validate:
        prepare(range(8, 0, -1))
        validate()
    elif args.full:
        from i2i.submit import TRAIN_DAYS
        prepare(TRAIN_DAYS)
        run("i2i.predict", "--context", "--walk")
        run("i2i.submit")
    else:
        run("i2i.reproduce")
