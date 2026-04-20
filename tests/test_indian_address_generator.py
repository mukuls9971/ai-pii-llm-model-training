# ruff: noqa: E402

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pii_model.core.augmentation.indian_address import (
    build_synthetic_dataset,
    write_dataset,
)
from pii_model.core.datasets import get_dataset_schema, load_registered_dataset


class IndianAddressGeneratorTest(unittest.TestCase):
    def test_generator_is_reproducible_for_same_seed(self):
        first = build_synthetic_dataset(total_examples=12, seed=7)
        second = build_synthetic_dataset(total_examples=12, seed=7)
        self.assertEqual(first, second)

    def test_written_dataset_loads_via_token_bio_schema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "indian-address"
            report = write_dataset(
                output_dir,
                train_size=12,
                validation_size=4,
                test_size=4,
                seed=11,
            )
            self.assertTrue((output_dir / "train.jsonl").exists())
            self.assertEqual(report["splits"]["train"]["count"], 12)

            dataset = load_registered_dataset(
                str(output_dir),
                get_dataset_schema("token_bio"),
            )

            self.assertEqual(set(dataset.keys()), {"train", "validation", "test"})
            self.assertEqual(len(dataset["train"]), 12)
            sample = dataset["train"][0]
            self.assertIn("tokens", sample)
            self.assertIn("labels", sample)
            report_payload = json.loads((output_dir / "report.json").read_text())
            self.assertEqual(report_payload["seed"], 11)


if __name__ == "__main__":
    unittest.main()
