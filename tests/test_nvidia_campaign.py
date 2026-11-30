import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_nvidia_campaign import audit_result, run_jobs


class NvidiaCampaignTests(unittest.TestCase):
    def test_only_complete_cuda_results_can_pass_the_accuracy_gate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "experiment_metadata_full.json"
            config = {"device": "cuda", "epochs": 20, "batch_size": 128}
            metadata.write_text(json.dumps({"config": config}))
            result = {"test_correct": 900, "splits": {"test": 1000}, "artifacts": {}}
            with patch("run_nvidia_campaign.audit", return_value=result) as audit:
                self.assertEqual(audit_result("mnist", root, root)["status"], "retained")
                result["test_correct"] = 899
                self.assertEqual(audit_result("mnist", root, root)["status"], "below_target")
                self.assertEqual(audit.call_args.kwargs["epochs"], 20)
            metadata.write_text(json.dumps({"config": {**config, "device": "mps"}}))
            with self.assertRaisesRegex(ValueError, "Expected a CUDA benchmark"):
                audit_result("mnist", root, root)

    def test_child_failures_are_recorded_before_starting_the_next_job(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = {"jobs": [{"dataset": "mnist", "status": "prepared"},
                               {"dataset": "kmnist", "status": "prepared"},
                               {"dataset": "svhn", "status": "needs_data"}]}
            status_file = root / "campaign-status.json"

            def child(command, **kwargs):
                saved = json.loads(status_file.read_text())
                dataset = command[command.index("--dataset") + 1]
                current = next(job for job in saved["jobs"] if job["dataset"] == dataset)
                self.assertEqual(current["status"], "running")
                self.assertIn("--offline", command)
                if dataset == "mnist":
                    raise subprocess.CalledProcessError(1, command)
                self.assertEqual(saved["jobs"][0]["status"], "failed")

            with patch("run_nvidia_campaign.subprocess.run", side_effect=child) as run, \
                    patch("run_nvidia_campaign.audit_result", return_value={"status": "retained"}) as audit:
                run_jobs(report, root, root)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(audit.call_args.args[0], "kmnist")
            saved = json.loads(status_file.read_text())
            self.assertEqual([job["status"] for job in saved["jobs"]], ["failed", "retained", "needs_data"])


if __name__ == "__main__":
    unittest.main()
