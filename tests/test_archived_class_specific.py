import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_archived_selection import report


class ArchivedClassSpecificTests(unittest.TestCase):
    def test_class_specific_report_requires_matching_legacy_evidence(self):
        base = {"dataset": "fashion_mnist", "test_correct": 9000}
        tracks = {"standard_25": {"test_sdm": {"admitted": 4, "correct_admitted": 3}}}
        expected = {"results": [{**base, "recorded_embedding_mean": 1., "recorded_embedding_sample_std": 2.}]}
        with tempfile.TemporaryDirectory() as directory, \
                patch("audit_archived_selection.DATASETS", ("fashion_mnist",)), \
                patch("audit_archived_selection.recorded_normalization", return_value=(1., 2.)), \
                patch("audit_archived_selection.audit") as audit:
            root = Path(directory)
            path = root / "published.json"
            path.write_text(json.dumps(expected))
            audit.return_value = {**base}
            self.assertEqual(report(root, root), expected)
            self.assertIsNone(audit.call_args.kwargs["class_specific_support"])

            audit.return_value = {**base, "class_specific_selection": tracks}
            selected = report(root, root, path)
            self.assertEqual(selected["results"], [{"dataset": "fashion_mnist", "tracks": tracks}])
            self.assertEqual(audit.call_args.kwargs["class_specific_support"], 20)

            audit.return_value = {**base, "test_correct": 9001, "class_specific_selection": tracks}
            with self.assertRaisesRegex(ValueError, "published archived comparisons"):
                report(root, root, path)
