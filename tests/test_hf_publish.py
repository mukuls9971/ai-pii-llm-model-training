import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pii_model.hf_publish import _render_dataset_card, publish_dataset


class TestHfPublish(unittest.TestCase):
    def test_render_dataset_card_includes_counts(self):
        text = _render_dataset_card(
            repo_id="mukuls9971/indian-address-v1",
            dataset_key="indian-address-v1",
            report={
                "splits": {
                    "train": {"count": 10},
                    "validation": {"count": 2},
                    "test": {"count": 3},
                }
            },
        )
        self.assertIn("Indian Address Synthetic Dataset v1", text)
        self.assertIn("Train split: `10`", text)
        self.assertIn("Validation split: `2`", text)
        self.assertIn("Test split: `3`", text)

    @mock.patch("pii_model.hf_publish.HfApi")
    def test_publish_dataset_creates_repo_and_uploads(self, api_cls):
        with tempfile.TemporaryDirectory() as tempdir:
            dataset_dir = Path(tempdir)
            for split in ("train", "validation", "test"):
                (dataset_dir / f"{split}.jsonl").write_text("{}\n")
            (dataset_dir / "report.json").write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": {"count": 1},
                            "validation": {"count": 1},
                            "test": {"count": 1},
                        }
                    }
                )
            )

            with mock.patch.dict(
                os.environ,
                {"HF_USERNAME": "mukuls9971", "HF_TOKEN": "test-token"},
                clear=False,
            ):
                repo_id = publish_dataset(
                    dataset_key="indian-address-v1", source_dir=dataset_dir
                )

            self.assertEqual(repo_id, "mukuls9971/indian-address-v1")
            api = api_cls.return_value
            api.create_repo.assert_called_once()
            api.upload_folder.assert_called_once()
            self.assertTrue((dataset_dir / "README.md").exists())
