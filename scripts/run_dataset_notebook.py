"""Execute one dataset notebook headlessly; preserve its saved empty outputs."""
import argparse
import json
import os
from pathlib import Path

from build_dataset_notebooks import CATALOG, ROOT


class ProgressLoader:
    """Report completed training batches while keeping the original loader state."""

    def __init__(self, loader, interval):
        self.loader = loader
        self.interval = interval

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for completed, batch in enumerate(self.loader, 1):
            yield batch
            if completed % self.interval == 0 or completed == len(self):
                print(f"Training batches completed: {completed}/{len(self)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=[spec[1] for spec in CATALOG])
    parser.add_argument('--mode', choices=['benchmark', 'smoke'], default=os.environ.get('SDM_RUN_MODE', 'benchmark'))
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--offline', action='store_true', help='Require cached data and pretrained weights; do not download.')
    parser.add_argument('--progress-batches', type=int, default=100,
                        help='Print a completed training-batch count at this interval (0 disables it).')
    args = parser.parse_args()
    if args.progress_batches < 0:
        parser.error('Progress batch interval must be nonnegative.')
    os.environ['SDM_RUN_MODE'] = args.mode
    if args.output_root: os.environ['SDM_RUN_DIR'] = str(args.output_root.expanduser().resolve())
    if args.data_root: os.environ['SDM_DATA_DIR'] = str(args.data_root.expanduser().resolve())
    if args.offline: os.environ['SDM_DOWNLOAD'] = '0'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.show = lambda: plt.close('all')
    number = next(number for number, key, *_ in CATALOG if key == args.dataset)
    path = ROOT / f'notebooks/{number}_{args.dataset}_sdm_calibration_comparison.ipynb'
    notebook = json.loads(path.read_text())
    namespace = {'display': lambda *args: None, '__name__': '__main__'}
    os.chdir(ROOT)
    progress_attached = False
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            print(f'Running {path.name}: {cell["id"]}', flush=True)
            exec(compile(''.join(cell['source']), f'{path.name}:{cell["id"]}', 'exec'), namespace)
            if args.progress_batches and not progress_attached and "train_loader" in namespace:
                namespace["train_loader"] = ProgressLoader(namespace["train_loader"], args.progress_batches)
                progress_attached = True
    print(namespace['temperature_table'].to_string(index=False))
    print(namespace['metrics_table'].to_string())
    print(f'Completed {args.mode} run: {namespace["RUN_DIR"]}')
    if args.mode == 'smoke': print('Pipeline check only; these are not benchmark results.')


if __name__ == '__main__':
    main()
