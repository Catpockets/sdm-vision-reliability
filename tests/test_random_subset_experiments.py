import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
import random_subset_experiments as r


class RandomSubsetTests(unittest.TestCase):
    def test_draws_and_manifest(self):
        draws=[tuple(r.selected_classes(i)) for i in range(1,6)]
        self.assertEqual(len(set(draws)),5)
        for draw in draws:
            self.assertEqual(len(set(draw)),10)
            self.assertTrue(all(0<=c<100 for c in draw))
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(r.freeze_manifest(folder),r.freeze_manifest(folder))
            p=Path(folder)/'selection_manifest.json'
            p.write_text('{}')
            with self.assertRaises(ValueError):r.freeze_manifest(folder)

    def test_remapping_and_disjoint_splits(self):
        class Base:
            targets=np.repeat(np.arange(100),500)
            classes=[str(i) for i in range(100)]
            def __len__(self):return len(self.targets)
            def __getitem__(self,i):return i,self.targets[i]
        original=r.selected_classes(1)
        dataset=r.SelectedClasses(Base(),original)
        parts=r.split_indices(dataset.targets,original)
        self.assertEqual([len(parts[k]) for k in ('train','validation','standard','enlarged')],[3750,250,250,1000])
        self.assertTrue(set(parts['standard'])<=set(parts['enlarged']))
        for a,b in [('train','validation'),('train','enlarged'),('validation','enlarged')]:
            self.assertFalse(set(parts[a])&set(parts[b]))
        for local,orig in enumerate(original):
            self.assertEqual(dataset[orig*500][1],local)
        with self.assertRaises(IndexError):dataset[int(np.flatnonzero(dataset.targets<0)[0])]
        # The same original class keeps its split even at a different local ID.
        other=np.arange(10)
        shared=original[0]
        other[-1]=shared if shared>=10 else 99
        other=np.sort(np.unique(other))
        if shared not in other:other[0]=shared
        other=np.sort(other)
        d2=r.SelectedClasses(Base(),other)
        p2=r.split_indices(d2.targets,other)
        for key in parts:
            self.assertEqual(set(i for i in parts[key] if Base.targets[i]==shared),set(i for i in p2[key] if Base.targets[i]==shared))

    def test_ties_and_empty_admission(self):
        self.assertTrue(np.isinf(r.precision_threshold(np.ones(10),np.array([True]*9+[False]))))
        self.assertEqual(r.precision_threshold([.9,.9,.4],[True,True,False]),.9)
        no=r.precision_record([0,1],[0,0],[False,False])
        self.assertTrue(np.isnan(no['precision']))
        self.assertEqual(no['coverage'],0)
        selected=r.precision_record([0,1,1],[0,0,1],[True,False,True])
        self.assertEqual(selected['precision'],1)
        self.assertEqual(selected['micro_recall'],2/3)
        self.assertLess(selected['precision_low'],1)

    def test_perfect_precision_interval_roundoff(self):
        for count in range(1, 1001):
            row = r.precision_record(np.zeros(count), np.zeros(count), np.ones(count, dtype=bool))
            self.assertLessEqual(row['precision_low'], row['precision'])
            self.assertGreaterEqual(row['precision_high'], row['precision'])
            self.assertLessEqual(row['precision_high'], 1.)

    def test_partial_and_incompatible_aggregation(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as folder:
            table,status=r.aggregate_campaign(folder)
            self.assertTrue(table.empty);self.assertEqual(len(status),5)
            p=Path(folder)/'trial_01/benchmark';p.mkdir(parents=True)
            (p/'experiment_metadata.json').write_text(json.dumps({'class_ids':r.selected_classes(1).tolist(),'protocol':r.PROTOCOL,'config':{'run_mode':'benchmark'}}))
            records=[{'trial':1,'method':m,**r.precision_record([0],[0],[False])} for m in r.METHODS]
            pd.DataFrame(records).to_csv(p/'precision_summary.csv',index=False)
            table,status=r.aggregate_campaign(folder)
            self.assertEqual(len(table),5);self.assertEqual((status.status=='complete').sum(),1)
            (p/'experiment_metadata.json').write_text('{}')
            with self.assertRaises((ValueError,KeyError)):r.aggregate_campaign(folder)

    def test_zero_admission_plot_and_schema(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import pandas as pd
        import nbformat
        with tempfile.TemporaryDirectory() as folder:
            rows=[{'trial':1,'method':m,**r.precision_record([0,1],[0,0],[False,False])} for m in r.METHODS]
            fig=r.plot_precision(pd.DataFrame(rows),Path(folder)/'plot.png',title='Synthetic pipeline check')
            self.assertEqual(sum(t.get_text()=='none' for t in fig.axes[0].texts),5)
            self.assertTrue((Path(folder)/'plot.png').is_file())
            plt.close(fig)
        for p in (ROOT/'notebooks/random_cifar100_10class').glob('*.ipynb'):
            nbformat.validate(nbformat.read(p,as_version=4))

    def test_generated_notebooks_compile_and_match_source(self):
        spec=importlib.util.spec_from_file_location('builder',ROOT/'scripts/build_random_subset_notebooks.py')
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        for trial in range(1,6):
            path=ROOT/f'notebooks/random_cifar100_10class/{trial:02d}_random10_trial_{trial}.ipynb'
            notebook=json.loads(path.read_text())
            self.assertEqual(notebook,builder.build(trial))
            for cell in notebook['cells']:
                if cell['cell_type']=='code':
                    self.assertEqual(cell['outputs'],[])
                    compile(''.join(cell['source']),str(path),'exec')


if __name__=='__main__':unittest.main()
