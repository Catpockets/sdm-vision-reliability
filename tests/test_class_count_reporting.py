import sys
from pathlib import Path
import unittest
import json
import tempfile
import os
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks'))
from class_count_reporting import class_count_summary

class ClassCountReportingTests(unittest.TestCase):
    def test_zero_coverage_is_in_mean_and_missing_is_not_zero(self):
        rows=pd.DataFrame([{'class_count':10,'trial':i+1,'coverage':v,
                            'precision':1. if v else np.nan}
                           for i,v in enumerate([.5,.4,.3,0.,.3])])
        summary=class_count_summary(rows).set_index('class_count')
        self.assertAlmostEqual(summary.loc[10,'mean_coverage'],.3)
        self.assertEqual(summary.loc[10,'nonempty_trials'],4)
        self.assertTrue(np.isnan(summary.loc[2,'mean_coverage']))
        self.assertTrue(np.isnan(class_count_summary(rows.iloc[:4]).set_index('class_count').loc[10,'mean_coverage']))
        with self.assertRaises(ValueError): class_count_summary(pd.concat([rows,rows.iloc[:1]]))

class ClassCountCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root/'scripts'))
        import run_class_count_campaign
        cls.campaign=run_class_count_campaign

    def write_trial(self, run, count, trial, mode):
        from random_subset_experiments import METHODS, precision_record

        classes = self.campaign.class_ids(trial, count)
        labels = np.repeat(np.arange(count), 2 if mode == 'smoke' else 100)
        indices = np.arange(len(labels))
        admitted = np.ones(len(labels), dtype=bool)
        run.mkdir(parents=True)
        receipt = run / 'experiment_metadata.json'
        receipt.write_text(json.dumps({'class_ids': classes.tolist(), 'config': {'run_mode': mode},
                                       'protocol': 'random10_v1' if count == 10 else 'nested_class_count_v1'}))
        np.savez(run / 'test_outputs.npz', dataset_indices=indices, targets=labels, predictions=labels)
        suffix = 'smoke' if mode == 'smoke' else 'full'
        pd.DataFrame({'test_index': indices, 'true_class_id': labels, 'predicted_class_id': labels,
                      'original_true_class_id': classes[labels], 'original_predicted_class_id': classes[labels],
                      'standard_25_temperature_target95_admitted': admitted,
                      'enlarged_100_temperature_target95_admitted': admitted,
                      'standard_25_hr_admitted': admitted, 'enlarged_100_hr_admitted': admitted}).to_csv(
            run / f'test_individual_results_{suffix}.csv.gz', index=False)
        scores = precision_record(labels, labels, admitted)
        pd.DataFrame([{'trial': trial, 'method': method, **scores} for method in METHODS]).to_csv(
            run / 'precision_summary.csv', index=False)
        return receipt

    def test_nested_sets_preserve_ten_class_runs(self):
        from random_subset_experiments import selected_classes
        for trial in range(1,6):
            previous=set()
            for k in (2,3,4,5,10,25):
                ids=self.campaign.class_ids(trial,k)
                self.assertEqual(len(set(ids)),k)
                self.assertTrue(previous <= set(ids))
                previous=set(ids)
                if k==10:np.testing.assert_array_equal(ids,selected_classes(trial))

    def test_generated_binary_and_25class_code(self):
        import nbformat
        for k in (2,3,4,5,10,25):
            notebook=self.campaign.build_count(1,k)
            for cell in notebook['cells']:
                if cell['cell_type']=='code':compile(''.join(cell['source']),'generated','exec')
            sources={c['id']:''.join(c['source']) for c in notebook['cells']}
            self.assertIn(f'NUM_CLASSES = {k}',sources['7c87267e'])
            if k<5:self.assertIn('topk(min(5, NUM_CLASSES)',sources['1e00ebcf'])
        for path in (self.campaign.ROOT/'notebooks/random_cifar100_class_count').glob('*.ipynb'):
            nbformat.validate(nbformat.read(path,as_version=4))

    def test_manifest_and_mismatched_backend_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.dict(os.environ,{'SDM_CLASS_COUNT_ROOT':str(root/'sweep'),
                                        'SDM_TEN_CLASS_ROOT':str(root/'ten'),'SDM_RUN_MODE':'benchmark'}):
                self.assertEqual(self.campaign.freeze_class_count_manifest(root/'sweep'),
                                 self.campaign.freeze_class_count_manifest(root/'sweep'))
                records,status=self.campaign.collect_counts()
                self.assertTrue(records.empty)
                self.assertEqual(len(status),30)
                out=root/'sweep/K_02/trial_01/benchmark'
                out.mkdir(parents=True)
                (out/'experiment_metadata.json').write_text(json.dumps({'class_ids':self.campaign.class_ids(1,2).tolist(),
                    'config':{'run_mode':'benchmark'},'protocol':'wrong_backend'}))
                with self.assertRaises(ValueError):self.campaign.collect_counts()

    def test_report_refresh_removes_stale_outputs_after_trials_disappear(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sweep, ten = root / 'sweep', root / 'ten'
            output = sweep / 'benchmark'
            output.mkdir(parents=True)
            notes = output / 'manual-notes.txt'
            notes.write_text('Keep this file.')
            folders = []
            for count, trial in [(2, trial) for trial in range(1, 6)] + [(10, 1)]:
                run_root = ten if count == 10 else sweep / 'K_02'
                run = run_root / f'trial_{trial:02d}' / 'benchmark'
                folders.append(self.write_trial(run, count, trial, 'benchmark'))
            env = {'SDM_CLASS_COUNT_ROOT': str(sweep), 'SDM_TEN_CLASS_ROOT': str(ten), 'SDM_RUN_MODE': 'benchmark'}
            with patch.dict(os.environ, env), patch.object(plt, 'show', side_effect=lambda: plt.close('all')), \
                    redirect_stdout(StringIO()):
                self.campaign.report()
                summary = output / 'class_count_summary_cal25.csv'
                self.assertEqual(pd.read_csv(summary).set_index('class_count').loc[2, 'mean_coverage'], 1)
                self.assertTrue((output / 'precision_K02.png').is_file())
                for receipt in folders[:-1]:
                    receipt.unlink()
                self.campaign.report()
                self.assertFalse((output / 'precision_K02.png').exists())
                self.assertTrue((output / 'precision_K10.png').is_file())
                self.assertTrue(np.isnan(pd.read_csv(summary).set_index('class_count').loc[2, 'mean_coverage']))
                folders[-1].unlink()
                self.campaign.report()
            self.assertEqual(set(path.name for path in output.iterdir()), {'manual-notes.txt', 'run_status.csv'})
            self.assertTrue((pd.read_csv(output / 'run_status.csv').status == 'missing/incomplete').all())
            self.assertEqual(notes.read_text(), 'Keep this file.')

    def test_rejects_altered_summary_or_individual_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'trial'
            self.write_trial(run, 2, 1, 'smoke')
            classes = self.campaign.class_ids(1, 2)
            baseline = self.campaign.verified_precision(run, 1, classes, 'smoke')
            csv = run / 'precision_summary.csv'
            altered = baseline.copy()
            altered.loc[altered.method == 'sdm_25_hr', 'coverage'] = 0.5
            altered.to_csv(csv, index=False)
            with self.assertRaisesRegex(ValueError, 'summary disagrees.*sdm_25_hr'):
                self.campaign.verified_precision(run, 1, classes, 'smoke')
            baseline.to_csv(csv, index=False)

            individuals = run / 'test_individual_results_smoke.csv.gz'
            table = pd.read_csv(individuals)
            table.loc[0, 'predicted_class_id'] = 1
            table.to_csv(individuals, index=False)
            with self.assertRaisesRegex(ValueError, 'disagree with saved test outputs'):
                self.campaign.verified_precision(run, 1, classes, 'smoke')

    def test_overlap_replay_recounts_admissions_and_reports_unavailable_trials(self):
        from audit_class_count_overlap import replay_sensitivity

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / 'K_25' / 'trial_01' / 'benchmark'
            receipt = self.write_trial(run, 25, 1, 'benchmark')
            meta = json.loads(receipt.read_text())
            receipt.write_text(json.dumps({**meta, 'status': 'complete_benchmark', 'trial': 1}))

            individuals = run / 'test_individual_results_full.csv.gz'
            table = pd.read_csv(individuals)
            table['standard_25_hr_admitted'] = table.test_index == 0
            table.to_csv(individuals, index=False)
            summary_path = run / 'precision_summary.csv'
            summary = pd.read_csv(summary_path).set_index('method')
            scores = self.campaign.precision_record(table.true_class_id, table.predicted_class_id,
                                                    table.standard_25_hr_admitted)
            summary.loc['sdm_25_hr', list(scores)] = list(scores.values())
            summary.to_csv(summary_path)

            failed = root / 'K_25' / 'trial_04' / 'benchmark'
            failed.mkdir(parents=True)
            (failed / 'failure.json').write_text('{}')
            affected = [{'class_count': 25, 'trial': trial, 'test_examples': 2500,
                         'test_indices_with_development_copy': [0]} for trial in (1, 2, 4)]
            results = replay_sensitivity(root, affected)
            self.assertEqual([row['status'] for row in results], ['complete', 'missing/incomplete', 'failed'])
            methods = results[0]['methods']
            self.assertEqual(methods['softmax_full']['screened_test']['test_examples'], 2499)
            self.assertEqual(methods['sdm_25_hr']['full_test']['admitted'], 1)
            self.assertEqual(methods['sdm_25_hr']['screened_test'], {
                'test_examples': 2499, 'admitted': 0, 'correct_admitted': 0, 'coverage': 0.0, 'precision': None,
            })
            self.assertEqual(len(results[0]['artifact_sha256']), 4)
            json.dumps(results, allow_nan=False)
            affected[0]['test_indices_with_development_copy'] = [9900]
            with self.assertRaisesRegex(ValueError, 'Screening indices'):
                replay_sensitivity(root, affected)

    def test_strict_summary_fails_with_no_completed_trials(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = self.campaign.ROOT / 'scripts/run_class_count_campaign.py'
            result = subprocess.run(
                [sys.executable, str(script), '--summary-only', '--require-complete',
                 '--output-root', str(root / 'sweep'), '--ten-class-root', str(root / 'ten')],
                text=True, capture_output=True, timeout=60,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn('Verified 0 of 30 benchmark trials', result.stderr)
            status = pd.read_csv(root / 'sweep/benchmark/run_status.csv')
            self.assertEqual(len(status), 30)
            self.assertTrue(status.status.eq('missing/incomplete').all())

    def test_strict_receipt_requires_full_checkpoint_history(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {'seed': 42, 'epochs': 20, 'model_name': 'convnext_tiny_imagenet1k_v1'}
            receipt = {'status': 'complete_benchmark', 'config': config}
            checkpoint = {'config': config, 'training_complete': True, 'completed_epochs': 20,
                          'model_state_dict': {'weight': torch.ones(1)},
                          'history': [{'epoch': epoch} for epoch in range(1, 21)]}
            path = root / 'best_checkpoint.pt'
            torch.save(checkpoint, path)
            self.campaign.verify_benchmark_checkpoint(root, receipt)
            checkpoint['history'].pop(1)
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, 'complete seed-42 ConvNeXt benchmark checkpoint'):
                self.campaign.verify_benchmark_checkpoint(root, receipt)

if __name__=='__main__': unittest.main()
