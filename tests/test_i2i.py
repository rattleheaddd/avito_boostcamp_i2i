import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from i2i.queries import latest
from i2i.features import features
from i2i.graph import Block, graph
from i2i.intent import intent
from i2i.models import measure
from i2i.submit import complete, top
from i2i.pool import build_pool
from i2i.walk import walk


class TestI2I(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.market = pl.DataFrame({"item_id": [10, 11, 12, 13, 14, 20],
                                    "location_id": [1, 1, 1, 2, 1, 2], "m": [0, 0, 0, 0, 0, 1]}
                                   ).cast(pl.Int32)
        self.market.write_parquet(self.root / "items0.parquet")
        self.sample = pl.DataFrame({"qid": [0], "user_id": [1], "anchor_item_id": [10],
                                    "anchor_view_offset_us": [-10_000_000]}).cast(pl.Int32)

    def block(self, more=()):
        # покупатель видел 10, 11 и 12, по объявлению 12 уже написал
        rows = [(1, 0, -10, 0), (1, 1, -200, 0), (1, 1, -90, 1), (1, 2, -50, 0),
                (1, 2, -40, 2), (1, 5, -500, 0), (2, 0, -300, 0),
                (2, 3, -200, 0), (2, 3, -120, 2), (3, 0, -80, 0), (3, 4, -160, 2)]
        frame = pl.DataFrame(rows + list(more), orient="row",
                             schema={"u": pl.Int32, "i": pl.Int32, "t": pl.Int32, "k": pl.UInt8})
        frame.sort(["u", "i", "t", "k"]).write_parquet(self.root / "events0.parquet")
        with patch("i2i.graph.INDEX", self.root):
            return Block(0, 0, self.sample)

    def test_single_anchor_per_group(self):
        cat = self.market.with_columns(pl.col("m").alias("region_id"),
                                       pl.lit(2).alias("microcat_id")).drop("m")
        views = pl.DataFrame({"user_id": [1, 1, 1, 1], "item_id": [10, 11, 13, 20],
                              "event_time_offset_us": [-4, -2, -2, -5]}).cast(pl.Int32)
        q = latest(views.lazy(), cat.lazy()).collect()
        self.assertEqual(sorted(q["anchor_item_id"].to_list()), [13, 20])

    def test_anchor_edges(self):
        edges = graph(self.block())
        self.assertEqual(sorted(edges["i"].to_list()), [3, 4])
        self.assertEqual(edges.filter(pl.col("i") == 3)["v2m_count"].item(), 1)
        self.assertEqual(edges.filter(pl.col("i") == 4)["v2m_count"].item(), 0)
        self.assertNotIn(1, edges["i"].to_list())

    def test_candidates_and_cutoff(self):
        before = self.block()
        after = self.block([(1, 1, 0, 2), (4, 0, 10, 0), (4, 1, 20, 2)])
        left, right = build_pool(before), build_pool(after)
        self.assertEqual(sorted(left["item_id"].to_list()), [11, 13, 14])
        self.assertTrue(left.equals(right))
        self.assertTrue(features(before, left).equals(features(after, right)))
        self.assertTrue(intent(before, left).equals(intent(after, right)))
        self.assertTrue(walk(before, left)[0].equals(walk(after, right)[0]))

    def test_change_anchor(self):
        old = self.block()
        self.assertTrue(graph(old).height > 0)
        self.sample = self.sample.with_columns(
            pl.lit(11, dtype=pl.Int32).alias("anchor_item_id"),
            pl.lit(-200_000_000, dtype=pl.Int32).alias("anchor_view_offset_us"))
        other = self.block()
        self.assertEqual(graph(other).height, 0)
        self.assertNotIn(11, build_pool(other)["item_id"].to_list())

    def test_own_item_does_not_vote_for_itself(self):
        b = self.block([(4, 1, -500, 0)])
        votes = intent(b, build_pool(b)).filter(pl.col("item_id") == 11)
        self.assertEqual(votes["votes"].item(), 0)

    def test_walk_adds_only_other_items(self):
        b = self.block()
        pool = build_pool(b).filter(pl.col("personal_rank").is_not_null())
        base, novel = walk(b, pool, evaluate=True)
        self.assertTrue(base["item_id"].equals(pool["item_id"]))
        self.assertEqual(sorted(novel["item_id"].to_list()), [13, 14])
        self.assertEqual(features(b, novel).height, 2)

    def test_short_list(self):
        self.block()
        sample = self.sample.with_columns(pl.lit("test").alias("request_id"))
        single = pl.DataFrame({"qid": [0], "item_id": [14]}).cast(pl.Int32)
        with patch("i2i.graph.INDEX", self.root):
            result = complete(0, sample, top(single, np.array([0.1])))
        self.assertEqual(result["predictions"][0].to_list(), [14, 13, 11])

    def test_target_window(self):
        from i2i.config import TARGET_WINDOW
        from i2i.validation import split_history, build_val_target

        # первое сообщение по 11 уже было, 10 является исходным, 14 за границей окна
        events = pl.DataFrame({
            "user_id": [1] * 5, "item_id": [11, 10, 11, 13, 14],
            "event_type": ["first_text_message"] * 5,
            "event_time_offset_us": [-1, 0, 0, 0, TARGET_WINDOW],
        }).with_columns(pl.col("user_id", "item_id").cast(pl.Int32)).lazy()
        items = self.market.with_columns(pl.col("m").alias("region_id"), pl.lit(1).alias("microcat_id"))
        sample = self.sample.with_columns(pl.lit("q").alias("request_id")).lazy()
        past, _, future = split_history(events, 0)
        result = build_val_target(sample, future, past, items.lazy()).collect()
        self.assertEqual(result.rows(), [("q", 13)])

    def test_stepik_export(self):
        from i2i.answers import save_answers

        queries = pl.DataFrame({"request_id": ["q1", "q2"]}).lazy()
        predictions = pl.DataFrame({"request_id": ["q2", "q1"], "predictions": [[3], [8, -7]]})
        with patch("i2i.answers.requests", queries):
            save_answers(predictions, self.root, stepik_only=True)
        expected = b"request_id,item_ids\nq1,8 -7\nq2,3\n"
        self.assertEqual((self.root / "answer.csv").read_bytes(), expected)
        self.assertFalse((self.root / "answer_extra.csv").exists())

    def test_metrics(self):
        sample = pl.DataFrame({"qid": [0, 1, 2], "user_id": [2, 3, 3], "request_id": ["a", "b", "c"],
                               "relevant": [[11, 12], [8], [9]]})
        data = pl.DataFrame({"qid": [0, 0, 1], "item_id": [11, 10, 8], "label": [1, 0, 1]})
        metrics = measure(data, sample, np.array([0.5, 0.5, 0.8]))
        self.assertAlmostEqual(metrics["ndcg"][0], 1 / (np.log2(3) + 1))
        np.testing.assert_allclose(metrics["recall100"].to_numpy(), [0.5, 1, 0])
        self.assertEqual(metrics["ndcg"][2], 0)


if __name__ == "__main__":
    unittest.main()
