from contextlib import redirect_stdout
from hashlib import md5
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_dataset_notebook import check_resume
from run_nvidia_campaign import (
    CIFAR100_RUN_SUFFIX, audit_result, campaign_lock, check_held_out_inputs, main, prepare, run_jobs,
)


class NvidiaCampaignTests(unittest.TestCase):
    def test_cuda_worker_rejects_unavailable_device_before_writing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_dataset_notebook.py'
            result = subprocess.run(
                [sys.executable, str(script), '--dataset', 'mnist', '--mode', 'smoke', '--offline', '--require-cuda',
                 '--data-root', str(root / 'data'), '--output-root', str(root / 'run')],
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '-1'}, capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn('needs NVIDIA CUDA', result.stderr)
            self.assertEqual(list(root.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'Descriptor-inherited campaign locks use POSIX flock')
    def test_worker_keeps_campaign_locked_after_launcher_releases_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with campaign_lock(root) as lock_fds:
                self.assertEqual(len(lock_fds), 1)
                child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'],
                                         stdin=subprocess.PIPE, pass_fds=lock_fds)
            try:
                self.assertIsNone(child.poll())
                with self.assertRaises(BlockingIOError):
                    with campaign_lock(root):
                        self.fail('A live notebook worker must exclude a retry')
            finally:
                child.communicate(timeout=10)
            self.assertEqual(child.returncode, 0)
            with campaign_lock(root):
                pass

    def test_existing_sqlite_lock_still_excludes_a_new_launcher(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            previous = sqlite3.connect(root / '.campaign-lock.sqlite3', timeout=0)
            try:
                previous.execute('BEGIN IMMEDIATE')
                with self.assertRaises(sqlite3.OperationalError):
                    with campaign_lock(root):
                        self.fail('A previous launcher must exclude a retry')
            finally:
                previous.close()

    def test_resume_check_requires_cuda_and_fresh_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            args = SimpleNamespace(dataset='mnist', data_root=None, output_root=root)
            with patch.object(torch.version, 'cuda', None):
                with self.assertRaisesRegex(SystemExit, 'needs NVIDIA CUDA'):
                    check_resume(args)
            self.assertFalse(root.exists())
            root.mkdir()
            with patch.object(torch.version, 'cuda', '12'), patch.object(torch.cuda, 'is_available', return_value=True):
                with self.assertRaisesRegex(SystemExit, 'Already exists'):
                    check_resume(args)

    def test_resume_check_requires_restore_log_and_completed_cuda_checkpoint(self):
        with TemporaryDirectory() as directory:
            for case in ('skipped_restore', 'cpu_checkpoint', 'verified'):
                with self.subTest(case=case):
                    root = Path(directory) / case
                    args = SimpleNamespace(dataset='mnist', data_root=None, output_root=root)

                    def child(command, *, env, stdout, stderr):
                        self.assertEqual(env['SDM_SMOKE_EPOCHS'], '2')
                        self.assertEqual(env['SDM_FORCE_RETRAIN'], '0')
                        self.assertIn('--require-cuda', command)
                        if '--pause-after-epoch' in command:
                            stdout.write('Paused after durable epoch 1/2\n')
                        else:
                            self.assertTrue((root / 'pause.log').exists())
                            if case != 'skipped_restore':
                                stdout.write('Resuming after durable epoch 1/2\n')
                            stdout.write('Epoch 02/2: ...\nCompleted smoke run: ...\n')
                            run = root / 'mnist' / 'model' / 'seed_42' / 'experiment' / 'smoke'
                            run.mkdir(parents=True)
                            device = 'cpu' if case == 'cpu_checkpoint' else 'cuda'
                            torch.save({'config': {'device': device, 'run_mode': 'smoke'},
                                        'training_complete': True, 'completed_epochs': 2,
                                        'history': [{'epoch': 1}, {'epoch': 2}]}, run / 'best_checkpoint.pt')
                        return SimpleNamespace(returncode=0)

                    with patch.object(torch.version, 'cuda', '12'), patch.object(torch.cuda, 'is_available', return_value=True), \
                         patch('run_dataset_notebook.subprocess.run', side_effect=child), redirect_stdout(StringIO()) as output:
                        if case == 'verified':
                            check_resume(args)
                            self.assertIn('CUDA checkpoint resume verified for mnist', output.getvalue())
                        else:
                            message = 'resume stage failed' if case == 'skipped_restore' else 'Expected a completed two-epoch CUDA'
                            with self.assertRaisesRegex(SystemExit, message):
                                check_resume(args)

    def test_preflight_checks_svhn_test_archive_and_weight_checksum(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "datasets" / "svhn" / "test_32x32.mat"
            archive.parent.mkdir(parents=True)
            hub = root / "hub"
            weights = hub / "checkpoints" / "convnext_tiny-983f1562.pth"
            weights.parent.mkdir(parents=True)
            test_bytes = b"official archive fixture"
            split = {"test": ["unused", archive.name, md5(test_bytes).hexdigest()]}
            with patch("run_nvidia_campaign.SVHN.split_list", split), \
                    patch("run_nvidia_campaign.torch.hub.get_dir", return_value=hub), \
                    patch("run_nvidia_campaign.open_development", return_value=range(42)) as loader:
                self.assertEqual(prepare(["svhn"], root)["jobs"][0]["status"], "needs_test_data")
                archive.write_bytes(b"corrupt")
                self.assertEqual(prepare(["svhn"], root)["jobs"][0]["status"], "needs_test_data")
                archive.write_bytes(test_bytes)
                self.assertEqual(prepare(["svhn"], root)["jobs"][0]["status"], "needs_weights")
                weights.write_bytes(b"corrupt")
                report = prepare(["svhn"], root)
                self.assertTrue(report["pretrained_weights_present"])
                self.assertFalse(report["pretrained_weights_verified"])
                self.assertEqual(report["jobs"][0]["status"], "needs_weights")
                with patch("run_nvidia_campaign.fingerprint", return_value="983f1562" + "0" * 56):
                    report = prepare(["svhn"], root)
                self.assertTrue(report["pretrained_weights_verified"])
                self.assertEqual(report["jobs"], [{"dataset": "svhn", "status": "prepared",
                                                  "development_examples": 42}])
                self.assertEqual(loader.call_count, 5)
                loader.assert_called_with("svhn", root)

    def test_emnist_preflight_accepts_raw_or_legacy_test_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            processed = root / "processed"
            processed.mkdir()
            development = SimpleNamespace(raw_folder=raw, processed_folder=processed, split="balanced",
                                          training_file="training_balanced.pt", test_file="test_balanced.pt")
            images = raw / "emnist-balanced-test-images-idx3-ubyte"
            labels = raw / "emnist-balanced-test-labels-idx1-ubyte"
            images.write_bytes(b"fixture")
            labels.touch()
            with self.assertRaisesRegex(ValueError, labels.name):
                check_held_out_inputs("emnist_balanced", development, root)
            labels.write_bytes(b"fixture")
            check_held_out_inputs("emnist_balanced", development, root)
            labels.unlink()
            (processed / development.training_file).write_bytes(b"fixture")
            (processed / development.test_file).write_bytes(b"fixture")
            check_held_out_inputs("emnist_balanced", development, root)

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
                self.assertEqual(kwargs['pass_fds'], (9,))
                if dataset == "mnist":
                    self.assertIn('--require-cuda', command)
                    raise subprocess.CalledProcessError(1, command)
                self.assertEqual(saved["jobs"][0]["status"], "failed")
                self.assertEqual(command[command.index("--device") + 1], "cuda")
                self.assertEqual(Path(current["run_directory"]), root / CIFAR100_RUN_SUFFIX)

            with patch("run_nvidia_campaign.subprocess.run", side_effect=child) as run, \
                    patch("run_nvidia_campaign.audit_result", return_value={"status": "retained"}) as audit:
                run_jobs(report, root, root, lock_fds=(9,))
            self.assertEqual(run.call_count, 2)
            self.assertEqual(audit.call_args.args[0], "cifar100")
            saved = json.loads(status_file.read_text())
            self.assertEqual([job["status"] for job in saved["jobs"]], ["failed", "retained", "needs_data"])

    def test_subset_retry_preserves_other_jobs_and_uses_selected_exit_status(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            status_file = root / "campaign-status.json"
            retained = {"dataset": "mnist", "status": "retained", "artifacts_sha256": {"test.npz": "verified"}}
            failed = {"dataset": "kmnist", "status": "failed", "reason": "out of memory"}
            interrupted = {"dataset": "cifar100", "status": "running", "log": "cifar100.log"}
            svhn = {"dataset": "svhn", "status": "failed", "reason": "previous failure"}
            status_file.write_text(json.dumps({"jobs": [retained, failed, interrupted, svhn]}))
            report = {"jobs": [{"dataset": "svhn", "status": "prepared"}]}
            argv = ["run_nvidia_campaign.py", "--execute", "--dataset", "svhn",
                    "--data-root", str(root), "--output-root", str(root)]
            output = StringIO()

            def child(*args, **kwargs):
                live = {job["dataset"]: job for job in json.loads(status_file.read_text())["jobs"]}
                self.assertEqual(live["svhn"]["status"], "running")
                self.assertEqual(live.get("mnist"), retained)
                self.assertEqual(live.get("kmnist"), failed)
                self.assertEqual(live.get("cifar100"), {**interrupted, "status": "interrupted"})

            with patch.object(sys, "argv", argv), redirect_stdout(output), \
                    patch("run_nvidia_campaign.cuda_available", return_value=True), \
                    patch("run_nvidia_campaign.prepare", return_value=report), \
                    patch("run_nvidia_campaign.subprocess.run", side_effect=child) as run, \
                    patch("run_nvidia_campaign.audit_result", return_value={"status": "below_target"}):
                self.assertEqual(main(), 0)
                run.assert_called_once()
            saved = {job["dataset"]: job for job in json.loads(status_file.read_text())["jobs"]}
            self.assertEqual(saved["mnist"], retained)
            self.assertEqual(saved["kmnist"], failed)
            self.assertEqual(saved["cifar100"], {**interrupted, "status": "interrupted"})
            self.assertEqual(saved["svhn"]["status"], "below_target")
            _, printed_report = output.getvalue().split("\n", 1)
            self.assertEqual(json.loads(printed_report)["jobs"], [saved["svhn"]])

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
