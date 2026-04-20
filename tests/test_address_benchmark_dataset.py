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

from pii_model.core.augmentation.address_benchmark_dataset import (
    _load_lince_conll,
    _load_naamapadam_json,
    _map_bio_sequence,
    _normalize_place_entity,
    build_report,
)


class AddressBenchmarkDatasetTest(unittest.TestCase):
    def test_normalize_place_entity_uses_city_and_state_gazetteers(self):
        self.assertEqual(_normalize_place_entity(["Bengaluru"]), "ADDRESS_CITY")
        self.assertEqual(_normalize_place_entity(["कर्नाटक"]), "ADDRESS_STATE")
        self.assertEqual(_normalize_place_entity(["Sector", "21"]), "ADDRESS_LOCALITY")

    def test_map_bio_sequence_maps_lince_place_labels(self):
        labels = ["O", "B-PLACE", "I-PLACE", "O"]
        mapped = _map_bio_sequence(labels, place_entities={"PLACE": "ADDRESS_LOCALITY"})
        self.assertEqual(mapped, ["O", "B-ADDRESS_LOCALITY", "I-ADDRESS_LOCALITY", "O"])

    def test_load_naamapadam_json_filters_non_loc_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "hi_train.json"
            rows = [
                {"words": ["बेंगलुरु"], "ner": [5]},
                {"words": ["राहुल"], "ner": [1]},
            ]
            payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            path.write_text(payload)
            loaded = _load_naamapadam_json(path, split_name="train")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["labels"], ["B-ADDRESS_CITY"])

    def test_load_lince_conll_keeps_place_rows_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "train.conll"
            path.write_text(
                "# sent_enum = 1\n"
                "Connaught\ten\tB-PLACE\n"
                "Place\ten\tI-PLACE\n"
                "\n"
                "# sent_enum = 2\n"
                "Rahul\thi\tB-PERSON\n"
                "\n",
                encoding="utf-8",
            )
            loaded = _load_lince_conll(path, split_name="train")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(
                loaded[0]["labels"],
                ["B-ADDRESS_LOCALITY", "I-ADDRESS_LOCALITY"],
            )

    def test_build_report_summarizes_sources(self):
        combined = {
            "train": [
                {
                    "source": "synthetic",
                    "language": "english",
                    "script": "latin",
                    "has_pin": True,
                    "labels": ["B-ADDRESS_CITY"],
                }
            ],
            "validation": [],
            "test": [],
        }
        report = build_report(
            combined,
            seed=42,
            source_sizes={"synthetic": {"train": 1, "validation": 0, "test": 0}},
            warnings=[],
        )
        self.assertEqual(report["splits"]["train"]["sources"]["synthetic"], 1)
        self.assertEqual(report["splits"]["train"]["pin_buckets"]["with_pin"], 1)


if __name__ == "__main__":
    unittest.main()
