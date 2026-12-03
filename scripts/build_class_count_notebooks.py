"""Notebook entry points for the class-count campaign (#35)."""
import json
from pathlib import Path
from build_random_subset_notebooks import cell

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'notebooks/random_cifar100_class_count'
SETUP='''import os
import sys
from pathlib import Path
REPO_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / "scripts/run_class_count_campaign.py").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_class_count_campaign import run_count, report, class_ids, roots, freeze_class_count_manifest
freeze_class_count_manifest(roots()[0])
'''

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for i,count in enumerate((2,3,4,5,10,25),1):
        cells=[cell('markdown','intro',f'''# CIFAR-100: {count} classes, five random trials

Train a fresh ConvNeXt-Tiny model for each trial, then fit the frozen identity-adaptor
SDM rule at alpha 0.95 using nested 25/class and 100/class calibration sets.
Each trial's class sets are nested across K = 2, 3, 4, 5, 10, 25. All draws freeze
before training. K=10 exactly matches the existing random-ten-class campaign and
reuses its compatible saved checkpoints. Other K values train new classifiers.

This notebook runs all five trials at K={count}. It can take several minutes on a GPU.
The visible protocol and training implementation are generated from notebook 04 by
`scripts/build_random_subset_notebooks.py` and adapted by `scripts/run_class_count_campaign.py`.
Use `SDM_RUN_MODE=smoke` for a pipeline check, `SDM_DOWNLOAD=0` for offline caches.
`SDM_CLASS_COUNT_ROOT` selects the sweep root and `SDM_TEN_CLASS_ROOT` selects the
existing ten-class root. Changes in training settings require fresh output roots.

This reproduces the **type of plot**, not the reference's numbers or unspecified
model. Retain every outcome, including zero coverage. Class count changes dataset
size too (375 training images/class). Trials share classes and images. Existing test
data have been inspected, so the experiment remains exploratory.
'''),cell('code','setup',SETUP+f'\nCLASS_COUNT = {count}\nfor trial in range(1,6):\n    print(trial, class_ids(trial, CLASS_COUNT).tolist())\n'),cell('code','train','''failures = run_count(CLASS_COUNT, display=display)
print("Failed runs:", failures or "none")
'''),cell('code','report','''results, status = report()
display(status)
display(results)
if failures:
    raise RuntimeError(f"Some runs failed and remain in the report: {failures}")
''')]
        write(DEST/f'{i:02d}_cifar100_K{count:02d}.ipynb',cells)
    write(DEST/'07_admission_by_class_count.ipynb',[
        cell('markdown','intro','''# Admission at alpha ≥ 0.95 versus number of classes

Read saved runs only. Each figure shows per-trial coverage and mean ± one sample
standard deviation across five trials. Zero-coverage runs remain in the mean.
An incomplete K has individual measured points but no aggregate mean. Error bars
show between-trial variation, not a confidence interval or a reliability guarantee.

Separate plots use 25 and 100 calibration images/class. Companion precision plots
show accepted accuracy, descriptive Wilson intervals, coverage and admitted counts.
No admissions means undefined precision. See `docs/random-cifar100-subsets.md`.
'''),cell('code','setup',SETUP),cell('code','report','''results, status = report()
display(status)
display(results)
''')])


def write(path,cells):
    path.write_text(json.dumps({'nbformat':4,'nbformat_minor':5,'metadata':{
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells},indent=1)+'\n')


if __name__=='__main__':main()
