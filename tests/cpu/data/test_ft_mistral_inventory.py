"""Check synthetic inventory reconciliation labels and train/eval separation."""

import json
import unittest

import pytest

from competition.ft_mistral.data import (
    DATA_SEED,
    EVAL_ROWS,
    TRAIN_ROWS,
    build_examples,
    exact_match,
    reconcile,
    verify_split,
)


class InventoryExamplesTest(unittest.TestCase):
    def test_latest_first_then_filter_and_sort(self):
        rows = [
            ("xyz", 1, "short", 17),
            ("abc", 3, "short", 10),
            ("xyz", 2, "ok", 1),
            ("bbb", 2, "short", 12),
            ("qrs", 1, "short", 9),
            ("abc", 1, "hold", 1),
        ]
        self.assertEqual(reconcile(rows, minimum=10), ["abc", "bbb"])

    def test_splits_are_deterministic_and_do_not_overlap(self):
        train = build_examples(DATA_SEED, "train", TRAIN_ROWS)
        validation = build_examples(DATA_SEED, "validation", EVAL_ROWS)
        self.assertEqual(train[:4], build_examples(DATA_SEED, "train", 4))
        self.assertEqual(validation[:4], build_examples(DATA_SEED, "validation", 4))
        self.assertEqual(verify_split(train, validation)["near_matches"], 0)
        with self.assertRaisesRegex(ValueError, "1 exact tables"):
            verify_split(train, train[:1])

    def test_exact_match_enforces_schema_and_order(self):
        label = json.dumps(["abc", "bbb"])
        self.assertTrue(exact_match(' [ "abc", "bbb" ] ', label))
        for wrong in ('["bbb","abc"]', '["abc","bbb","bbb"]', '{"skus":["abc","bbb"]}', label + "\nDone."):
            self.assertFalse(exact_match(wrong, label))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
