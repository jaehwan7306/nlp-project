"""Small offline checks. No dataset, weights, or GPU required."""
import unittest

from scripts.restore_contexts import repeated_window, restore_row, text_hash


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.doc = {"key": "test:7", "units": [
            {"id": 1, "text": "one", "start": 0, "end": 3},
            {"id": 2, "text": "two", "start": 4, "end": 7},
        ]}
        self.item = {"condition": "extractive_general", "status": "ok",
                     "selected_ids": [1, 2], "source_ranges": [[0, 3], [4, 7]],
                     "context_sha256": text_hash("one\n\ntwo")}

    def test_order_range_and_digest(self):
        self.assertEqual(restore_row(self.item, self.doc, "q0", {}), "one\n\ntwo")
        for change in ({"source_ranges": [[0, 4]]}, {"selected_ids": [2, 1]},
                       {"selected_ids": [9]}, {"context_sha256": text_hash("changed")}):
            with self.assertRaises(ValueError):
                restore_row(dict(self.item, **change), self.doc, "q0", {})

    def test_failed_empty_and_private_are_distinct(self):
        empty = dict(self.item, selected_ids=[], source_ranges=[], context_sha256=text_hash(""))
        self.assertEqual(restore_row(empty, self.doc, "q0", {}), "")
        failed = dict(empty, status="compression_failed", context_sha256=None, context_tokens=None)
        self.assertIsNone(restore_row(failed, self.doc, "q0", {}))
        gen = dict(self.item, condition="generative_general", repeated_20_word_window=False)
        self.assertIsNone(restore_row(gen, self.doc, "q0", {}))
        key = ("q0", "test:7", "generative_general")
        self.assertEqual(restore_row(gen, self.doc, "q0", {key: "one\n\ntwo"}), "one\n\ntwo")
        with self.assertRaises(ValueError):
            restore_row(gen, self.doc, "q0", {key: "different"})

    def test_non_overlapping_repetition(self):
        self.assertFalse(repeated_window("x x x", width=2))
        self.assertTrue(repeated_window("x x x x", width=2))
