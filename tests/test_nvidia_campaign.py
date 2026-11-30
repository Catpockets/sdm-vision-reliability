import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_nvidia_campaign import CIFAR100_RUN_SUFFIX, audit_result, run_jobs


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
                               {"dataset": "cifar100", "status": "prepared"},
                               {"dataset": "svhn", "status": "needs_data"}]}
            status_file = root / "campaign-status.json"

            def child(command, **kwargs):
                saved = json.loads(status_file.read_text())
                dataset = command[command.index("--dataset") + 1] if "--dataset" in command else command[3]
                current = next(job for job in saved["jobs"] if job["dataset"] == dataset)
                self.assertEqual(current["status"], "running")
                self.assertIn("--offline", command)
                if dataset == "mnist":
                    raise subprocess.CalledProcessError(1, command)
                self.assertEqual(saved["jobs"][0]["status"], "failed")
                self.assertEqual(command[command.index("--device") + 1], "cuda")
                self.assertEqual(Path(current["run_directory"]), root / CIFAR100_RUN_SUFFIX)

            with patch("run_nvidia_campaign.subprocess.run", side_effect=child) as run, \
                    patch("run_nvidia_campaign.audit_result", return_value={"status": "retained"}) as audit:
                run_jobs(report, root, root)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(audit.call_args.args[0], "cifar100")
            saved = json.loads(status_file.read_text())
            self.assertEqual([job["status"] for job in saved["jobs"]], ["failed", "retained", "needs_data"])

    def test_cifar100_campaign_requires_contiguous_history_and_current_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"device": "cuda", "epochs": 20, "batch_size": 128, "run_mode": "benchmark", "seed": 42}
            (root / "experiment_metadata_full.json").write_text(json.dumps({"config": config}))
            receipt = {"kind": "cifar100", "mode": "benchmark", "status": "completed_full_run",
                       "source_notebook_sha256": "previous", "execution_driver_sha256": "current"}
            execution = root / "cifar100_execution.json"
            execution.write_text(json.dumps(receipt))
            history = [{"epoch": epoch} for epoch in range(1, 20)]
            checkpoint = {"config": config, "training_complete": True, "completed_epochs": 20, "history": history}
            with patch("run_nvidia_campaign.fingerprint", return_value="current"), \
                    patch("run_nvidia_campaign.torch.load", return_value=checkpoint), \
                    patch("run_nvidia_campaign.audit_cifar100_exports", return_value=(8845, 10000)) as exports:
                with self.assertRaisesRegex(ValueError, "different source code"):
                    audit_result("cifar100", root, root)
                execution.write_text(json.dumps({**receipt, "source_notebook_sha256": "current"}))
                with self.assertRaisesRegex(ValueError, "full epoch history"):
                    audit_result("cifar100", root, root)
                exports.assert_not_called()
                history.append({"epoch": 20})
                result = audit_result("cifar100", root, root)
                self.assertEqual(result["status"], "below_target")
                self.assertEqual(result["test_correct"], 8845)


if __name__ == "__main__":
    unittest.main()
