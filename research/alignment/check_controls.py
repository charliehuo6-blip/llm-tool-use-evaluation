"""Falsification tests on pinned historical episodes, without running any trainer."""

import argparse
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from audit_alignment import (
    EOS,
    HERE,
    audit_row,
    checked_bytes,
    compare_group,
    encode,
    negative_swaps,
    read_tokenizer,
)


class PositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = "experiments/local-g8-v2/train-R1/rollouts.jsonl"
        pins = json.loads((HERE / "inputs.json").read_bytes())
        cls.rows = [json.loads(line) for line in checked_bytes(ARGS.repo, path, pins).splitlines()]
        cls.tok = read_tokenizer(ARGS.tokenizer)

    def setUp(self):
        self.row = deepcopy(self.rows[8])
        self.edge = self.row["completion_ids"].index(EOS) + 1

    def test_no_feedback(self):
        counts, anomalies = audit_row(self.rows[0], self.tok)
        self.assertEqual(counts["feedback_tokens"], 0)
        self.assertEqual(counts["detected_boundary_swaps"], 0)
        self.assertFalse(anomalies)

    def test_normal_and_negatives(self):
        counts, anomalies = audit_row(self.row, self.tok)
        self.assertEqual(counts["feedback_tokens"], 79)
        self.assertEqual(counts["policy_tokens"], 83)
        self.assertEqual(counts["detected_boundary_swaps"], 4)
        self.assertFalse(anomalies)
        self.assertEqual(negative_swaps([1, 0, 1]), 2)

    def test_count_preserving_corruption(self):
        mask = self.row["policy_loss_mask"]
        mask[self.edge - 1 : self.edge + 1] = [0, 1]
        self.assertEqual(sum(mask), self.row["summary"]["model_generated_tokens"])
        with self.assertRaisesRegex(ValueError, "mask position"):
            audit_row(self.row, self.tok)

    def test_nonbinary_mask(self):
        self.row["policy_loss_mask"][0] = True
        with self.assertRaisesRegex(ValueError, "mask position 0"):
            audit_row(self.row, self.tok)

    def test_missing_mask_entry(self):
        self.row["policy_loss_mask"].pop()
        with self.assertRaisesRegex(ValueError, "mask width"):
            audit_row(self.row, self.tok)

    def test_forged_unchanged_total(self):
        self.row["turns"][0]["generated_tokens"] -= 1
        self.row["turns"][1]["generated_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "turn count mismatch"):
            audit_row(self.row, self.tok)

    def test_changed_feedback_id(self):
        self.row["completion_ids"][self.edge] += 1
        with self.assertRaisesRegex(ValueError, "feedback span mismatch"):
            audit_row(self.row, self.tok)

    def test_changed_environment_result(self):
        self.row["events"][0]["result"] = "192"
        with self.assertRaisesRegex(ValueError, "feedback span mismatch"):
            audit_row(self.row, self.tok)

    def test_spliced_event(self):
        self.row["events"][0]["episode_id"] = "9"
        with self.assertRaisesRegex(ValueError, "event identity"):
            audit_row(self.row, self.tok)

    def test_changed_model_text(self):
        self.row["turns"][0]["model_text"] += "!"
        with self.assertRaisesRegex(ValueError, "model text mismatch"):
            audit_row(self.row, self.tok)

    def test_real_cap(self):
        row = deepcopy(self.rows[70])
        counts, anomalies = audit_row(row, self.tok)
        self.assertEqual(counts["inserted_eos_at_cap"], 1)
        self.assertEqual(anomalies, [dict(episode="70", turn=2, offset=147, length=96)])
        generated = row["completion_ids"][147:243]
        text = row["turns"][2]["model_text"]
        self.assertEqual(self.tok.decode(generated, skip_special_tokens=True), text)
        self.assertNotEqual(generated, encode(self.tok, text))
        self.assertEqual(row["completion_ids"][243], EOS)
        self.assertEqual(row["policy_loss_mask"][242:244], [1, 0])
        row["policy_loss_mask"][242:244] = [0, 1]
        with self.assertRaisesRegex(ValueError, "mask position 242"):
            audit_row(row, self.tok)

    def test_group_permutation(self):
        self.assertEqual(compare_group([(12, 0), (48, 36)], [(48, 36), (12, 0)]), 2)
        with self.assertRaisesRegex(ValueError, "multiset"):
            compare_group([(12, 0), (48, 36)], [(12, 36), (48, 0)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    ARGS = parser.parse_args()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
