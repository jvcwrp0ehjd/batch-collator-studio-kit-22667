"""Behaviour tests for the batch collator.

These tests assert on outputs only. The implementation under test defaults to
workspace/collator.py and can be pointed elsewhere with the COLLATOR_IMPL
environment variable, which is how the rubric engine grades the reference and
alternate implementations.
"""

import copy
import importlib.util
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "workspace"))

import data_gen  # noqa: E402


def load_collate():
    """Load collate_batch from COLLATOR_IMPL or the workspace default."""
    path = pathlib.Path(
        os.environ.get("COLLATOR_IMPL", str(ROOT / "workspace" / "collator.py"))
    )
    spec = importlib.util.spec_from_file_location("impl_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.collate_batch


collate_batch = load_collate()
TABLE = [[1.0, 2.0, 3.0], [0.5, -1.0, 2.0], [4.0, 0.0, -0.5]]


class CollatorBehaviourTest(unittest.TestCase):
    """Output behaviour of collate_batch on hand built and seeded batches."""

    def test_padding_and_mask(self):
        result = collate_batch([[7, 8, 9], [4]], [[], []], TABLE)
        self.assertEqual(result["input_ids"], [[7, 8, 9], [4, 0, 0]])
        self.assertEqual(result["attention_mask"], [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(result["lengths"], [3, 1])

    def test_custom_pad_id(self):
        result = collate_batch([[1], [2, 3]], [[], []], TABLE, pad_id=9)
        self.assertEqual(result["input_ids"], [[1, 9], [2, 3]])

    def test_empty_batch(self):
        result = collate_batch([], [], TABLE)
        self.assertEqual(
            result,
            {
                "input_ids": [],
                "attention_mask": [],
                "lengths": [],
                "aggregated": [],
            },
        )

    def test_empty_sequence_inside_batch(self):
        result = collate_batch([[], [5]], [[], []], TABLE)
        self.assertEqual(result["input_ids"], [[0], [5]])
        self.assertEqual(result["attention_mask"], [[0], [1]])
        self.assertEqual(result["lengths"], [0, 1])

    def test_empty_sparse_row_is_zero_vector(self):
        result = collate_batch([[1]], [[]], TABLE)
        self.assertEqual(result["aggregated"], [[0.0, 0.0, 0.0]])

    def test_weighted_aggregation(self):
        result = collate_batch([[1]], [[(0, 1.0), (1, 2.0)]], TABLE)
        self.assertEqual(result["aggregated"], [[2.0, 0.0, 7.0]])

    def test_duplicate_features_accumulate_in_order(self):
        result = collate_batch([[1]], [[(2, 1.0), (2, -0.5)]], TABLE)
        self.assertEqual(result["aggregated"], [[2.0, 0.0, -0.25]])

    def test_zero_and_negative_weights(self):
        result = collate_batch([[1]], [[(0, 0.0), (1, -2.0)]], TABLE)
        self.assertEqual(result["aggregated"], [[-1.0, 2.0, -4.0]])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            collate_batch([[1], [2]], [[]], TABLE)

    def test_inputs_are_not_mutated(self):
        sequences = [[3, 1], [2]]
        sparse_rows = [[(0, 1.0)], [(1, 0.5)]]
        snapshot = (copy.deepcopy(sequences), copy.deepcopy(sparse_rows))
        collate_batch(sequences, sparse_rows, TABLE)
        self.assertEqual((sequences, sparse_rows), snapshot)

    def test_repeated_calls_are_equal(self):
        sequences = [[3, 1, 4], [2]]
        sparse_rows = [[(0, 1.0), (2, 0.5)], [(1, -1.0)]]
        first = collate_batch(sequences, sparse_rows, TABLE)
        second = collate_batch(sequences, sparse_rows, TABLE)
        self.assertEqual(first, second)

    def test_row_order_is_preserved(self):
        sequences = [[9], [8, 8, 8], [7, 7]]
        sparse_rows = [[(0, 1.0)], [(1, 1.0)], [(2, 1.0)]]
        result = collate_batch(sequences, sparse_rows, TABLE)
        self.assertEqual(result["lengths"], [1, 3, 2])
        self.assertEqual(result["aggregated"][0], TABLE[0])
        self.assertEqual(result["aggregated"][2], TABLE[2])

    def test_seeded_small_scale_matches_golden_checksum(self):
        table, batches = data_gen.load_scales()
        sequences, sparse_rows = batches[64]
        result = collate_batch(sequences, sparse_rows, table)
        import json

        golden = json.loads((ROOT / "workspace" / "golden.json").read_text())
        self.assertEqual(data_gen.output_checksum(result), golden["64"])


if __name__ == "__main__":
    unittest.main()
