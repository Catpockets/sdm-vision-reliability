"""Execute one dataset notebook headlessly; preserve its saved empty outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from build_dataset_notebooks import CATALOG, ROOT


class EpochPause(Exception):
    """Stop the driver after the epoch and best checkpoint have been saved."""


def cuda_available():
    import torch

    return torch.version.cuda is not None and torch.cuda.is_available()


def check_resume(args):
    import torch

    if not cuda_available():
        raise SystemExit('Checkpoint acceptance needs NVIDIA CUDA with CUDA-enabled PyTorch.')
    output_root = args.output_root.expanduser().resolve()
    try:
        output_root.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f'Choose a new output directory. Already exists: {output_root}') from None
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--dataset', args.dataset,
               '--mode', 'smoke', '--offline', '--require-cuda', '--output-root', str(output_root)]
    if args.data_root:
        command.extend(['--data-root', str(args.data_root.expanduser().resolve())])
    env = dict(os.environ, SDM_SMOKE_EPOCHS='2', SDM_FORCE_RETRAIN='0')
    stages = (
        ('pause', ['--pause-after-epoch', '1'], ['Paused after durable epoch 1/2']),
        ('resume', [], ['Resuming after durable epoch 1/2', 'Epoch 02/2:', 'Completed smoke run: ']),
    )
    for stage, options, expected in stages:
        log_path = output_root / f'{stage}.log'
        print(f'Running {stage} stage. Log at {log_path}', flush=True)
        with log_path.open('w') as log:
            result = subprocess.run(command + options, env=env, stdout=log, stderr=subprocess.STDOUT)
        log_text = log_path.read_text()
        if result.returncode or any(marker not in log_text for marker in expected):
            raise SystemExit(f'{stage} stage failed. See {log_path}')
    run_dirs = list((output_root / args.dataset).glob('*/seed_42/*/smoke'))
    if len(run_dirs) != 1:
        raise SystemExit(f'Expected one smoke run directory under {output_root}')
    run_dir = run_dirs[0]
    checkpoint = torch.load(run_dir / 'best_checkpoint.pt', map_location='cpu', weights_only=True)
    if (checkpoint['config']['device'] != 'cuda' or checkpoint['config']['run_mode'] != 'smoke'
            or not checkpoint['training_complete'] or checkpoint['completed_epochs'] != 2
            or [row['epoch'] for row in checkpoint['history']] != [1, 2]):
        raise SystemExit(f'Expected a completed two-epoch CUDA smoke checkpoint in {run_dir}')
    print(f'CUDA checkpoint resume verified for {args.dataset}. Evidence at {output_root}')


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
    parser.add_argument('--require-cuda', action='store_true',
                        help='Fail before running any notebook cells unless NVIDIA CUDA is available.')
    parser.add_argument('--progress-batches', type=int, default=100,
                        help='Print a completed training-batch count at this interval (0 disables it).')
    resume_options = parser.add_mutually_exclusive_group()
    resume_options.add_argument('--check-cuda-resume', action='store_true',
                                help='Run a fresh offline two-epoch CUDA smoke test and verify restart.')
    resume_options.add_argument('--pause-after-epoch', type=int,
                                help='Exit after saving this epoch, before completing training.')
    args = parser.parse_args()
    if args.progress_batches < 0:
        parser.error('Progress batch interval must be nonnegative.')
    if args.check_cuda_resume:
        if not args.output_root:
            parser.error('CUDA resume verification requires a new --output-root.')
        check_resume(args)
        return
    if args.pause_after_epoch is not None and args.pause_after_epoch < 1:
        parser.error('Pause epoch must be positive.')
    if args.require_cuda and not cuda_available():
        parser.error('This notebook run needs NVIDIA CUDA with CUDA-enabled PyTorch.')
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
    if args.require_cuda:
        namespace['required_device'] = 'cuda'
    if args.pause_after_epoch is not None:
        def on_epoch_saved(epoch, epochs):
            if epoch == args.pause_after_epoch:
                raise EpochPause(f'Paused after durable epoch {epoch}/{epochs}')

        namespace['on_epoch_saved'] = on_epoch_saved
    os.chdir(ROOT)
    progress_attached = False
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            print(f'Running {path.name}: {cell["id"]}', flush=True)
            try:
                exec(compile(''.join(cell['source']), f'{path.name}:{cell["id"]}', 'exec'), namespace)
            except EpochPause as pause:
                print(pause, flush=True)
                return
            if (args.pause_after_epoch is not None and 'EPOCHS' in namespace
                    and args.pause_after_epoch >= namespace['EPOCHS']):
                parser.error('Pause epoch must precede the final training epoch.')
            if args.progress_batches and not progress_attached and "train_loader" in namespace:
                namespace["train_loader"] = ProgressLoader(namespace["train_loader"], args.progress_batches)
                progress_attached = True
    if args.pause_after_epoch is not None:
        parser.error('The requested epoch was not newly saved. Use a fresh output root.')
    print(namespace['temperature_table'].to_string(index=False))
    print(namespace['metrics_table'].to_string())
    print(f'Completed {args.mode} run: {namespace["RUN_DIR"]}')
    if args.mode == 'smoke': print('Pipeline check only; these are not benchmark results.')


if __name__ == '__main__':
    main()
