"""Run from backend with python -m unittest discover -s benchmarks/hotpot."""

import tempfile
import unittest
from pathlib import Path

from benchmarks.hotpot_score import fingerprint, metrics, read


class TestMetrics(unittest.TestCase):
    def test_first_hit_and_complete_are_separate(self):
        scores = metrics(["a", "b"], ["x", "b", "y", "z", "w", "a"])
        self.assertEqual(scores["mrr@6"], 0.5)
        self.assertEqual(scores["recall@1"], 0)
        self.assertEqual(scores["recall@5"], 0.5)
        self.assertEqual(scores["recall@6"], 1)
        self.assertEqual(scores["complete@6"], 1)

    def test_partial_and_miss(self):
        ranks = list("abcdef")
        self.assertEqual(metrics(["a", "a", "g"], ranks)["recall@6"], 0.5)
        self.assertEqual(metrics(["a", "g"], ranks)["complete@6"], 0)
        self.assertEqual(metrics(["z"], ranks)["mrr@6"], 0)

    def test_reject_missing_or_duplicate_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.csv"
            for last in ("", "q,hybrid\n"):
                path.write_text("id,mode\nq,vector\nq,hybrid\n" + last)
                with self.assertRaises(ValueError):
                    read(path)

    def test_reject_bad_ranks(self):
        for ranks in ["aaabcd", "abc"]:
            with self.assertRaises(ValueError):
                metrics(["a"], list(ranks))

    def test_audit_depends_on_answer_and_ranking(self):
        row = {"id": "123", "mode": "graph", "ranked": "1 2 3 4 5 6"}
        answer = {"answer": "unknown"}
        original = fingerprint(row, answer)
        self.assertNotEqual(original, fingerprint(row, {"answer": "Paris"}))
        self.assertNotEqual(original, fingerprint(dict(row, ranked="2 1 3 4 5 6"), answer))
