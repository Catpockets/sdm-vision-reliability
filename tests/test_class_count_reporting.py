import sys
from pathlib import Path
import unittest
import json
import tempfile
import os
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
        from random_subset_experiments import METHODS, precision_record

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
                run.mkdir(parents=True)
                receipt = run / 'experiment_metadata.json'
                receipt.write_text(json.dumps({'class_ids': self.campaign.class_ids(trial, count).tolist(),
                                               'config': {'run_mode': 'benchmark'},
                                               'protocol': 'random10_v1' if count == 10 else 'nested_class_count_v1'}))
                folders.append(receipt)
                scores = precision_record([0, 1], [0, 0], [True, True])
                pd.DataFrame([{'trial': trial, 'method': method, **scores} for method in METHODS]).to_csv(
                    run / 'precision_summary.csv', index=False)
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

if __name__=='__main__': unittest.main()
