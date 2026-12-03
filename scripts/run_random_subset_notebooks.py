"""Execute random subset notebooks without changing their cleared Git outputs."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'notebooks'))
from random_subset_experiments import freeze_manifest


def execute(path):
    namespace = {'__name__': '__main__', 'display': lambda *args: None}
    for cell in json.loads(path.read_text())['cells']:
        if cell['cell_type'] == 'code':
            print(f'{path.name}: {cell["id"]}', flush=True)
            exec(compile(''.join(cell['source']), f'{path.name}:{cell["id"]}', 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', nargs='+', type=int, choices=range(1,6), default=list(range(1,6)))
    parser.add_argument('--mode', choices=['smoke','benchmark'], default='benchmark')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ['SDM_RUN_MODE'] = args.mode
    if args.output_root: os.environ['SDM_RUN_DIR'] = str(args.output_root.expanduser().resolve())
    if args.data_root: os.environ['SDM_DATA_DIR'] = str(args.data_root.expanduser().resolve())
    if args.offline: os.environ['SDM_DOWNLOAD']='0'
    data = Path(os.environ.get('SDM_DATA_DIR',Path.home()/'.cache/sdm-vision-reliability'))
    root = Path(os.environ.get('SDM_RUN_DIR',data/'runs/random_cifar100_10class_v1'))
    freeze_manifest(root)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.show=lambda:plt.close('all')
    failed=[]
    if not args.summary_only:
        for trial in args.trials:
            try:
                execute(ROOT/f'notebooks/random_cifar100_10class/{trial:02d}_random10_trial_{trial}.ipynb')
            except Exception as error:
                failed.append(trial)
                folder=root/f'trial_{trial:02d}'/args.mode
                folder.mkdir(parents=True,exist_ok=True)
                (folder/'experiment_metadata.json').unlink(missing_ok=True)
                (folder/'failure.json').write_text(json.dumps({'trial':trial,'error':str(error)},indent=2))
                traceback.print_exc()
            finally:
                import gc
                import torch
                plt.close('all'); gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
    execute(ROOT/'notebooks/random_cifar100_10class/06_precision_summary.ipynb')
    print(f'Campaign output: {root}',flush=True)
    if failed: raise SystemExit(f'Failed trials retained in status report: {failed}')


if __name__=='__main__':main()
