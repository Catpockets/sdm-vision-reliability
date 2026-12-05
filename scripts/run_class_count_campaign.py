"""Five nested CIFAR-100 trials at K=2,3,4,5,10,25; fresh ConvNeXt per task."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'notebooks'))
from random_subset_experiments import selected_classes, SELECTION_SEEDS, METHODS, precision_record
from class_count_reporting import CLASS_COUNTS, plot_class_count
from build_random_subset_notebooks import build


def class_ids(trial, count):
    if count not in CLASS_COUNTS:
        raise ValueError(f'Class count must be one of {CLASS_COUNTS}')
    first = selected_classes(trial)
    rng = np.random.default_rng(np.random.SeedSequence([SELECTION_SEEDS[trial-1], 35]))
    ordered = np.r_[rng.permutation(first), rng.permutation(np.setdiff1d(np.arange(100), first))]
    return np.sort(ordered[:count])


def freeze_class_count_manifest(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    payload = {'protocol':'nested_class_count_v1', 'class_counts':list(CLASS_COUNTS),
               'draws':{str(k):{str(t):class_ids(t,k).tolist() for t in range(1,6)} for k in CLASS_COUNTS}}
    path = root/'class_count_manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError('Class-count manifest differs; use a new output root')
    else:
        with path.open('x') as stream: json.dump(payload,stream,indent=2)
    return payload


def build_count(trial, count):
    notebook = build(trial)
    if count == 10:
        return notebook
    for cell in notebook['cells']:
        s = ''.join(cell['source'])
        if cell['cell_type']=='code':
            if cell['id']=='7c87267e':
                s=s.replace('NUM_CLASSES = 10', f'NUM_CLASSES = {count}')
                s=s.replace('CLASS_IDS = selected_classes(TRIAL)', '''sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_class_count_campaign import class_ids, freeze_class_count_manifest
CLASS_IDS = class_ids(TRIAL, NUM_CLASSES)''')
                s=s.replace('DATA_DIR / "runs/random_cifar100_10class_v1"','DATA_DIR / "runs/random_cifar100_class_count_v1"')
                s=s.replace('freeze_manifest(CAMPAIGN_ROOT)', '''freeze_class_count_manifest(CAMPAIGN_ROOT)
CAMPAIGN_ROOT = CAMPAIGN_ROOT / f"K_{NUM_CLASSES:02d}"''')
                s=s.replace('"random10_calibration_25_vs_100"','"random_class_count_calibration_25_vs_100"')
                s=s.replace('"trial": TRIAL,','"trial": TRIAL,\n    "class_count": NUM_CLASSES,')
            # Binary and 3/4-class models must not request five output logits.
            s=s.replace('logits.topk(5, dim=1)','logits.topk(min(5, NUM_CLASSES), dim=1)')
            if cell['id']=='subset-precision-plots':
                s=s.replace('metadata.update(protocol=PROTOCOL, **selection,','metadata.update(protocol="nested_class_count_v1", **selection,')
        cell['source']=s.splitlines(keepends=True)
    return notebook


def roots():
    data=Path(os.environ.get('SDM_DATA_DIR',Path.home()/'.cache/sdm-vision-reliability')).expanduser()
    sweep=Path(os.environ.get('SDM_CLASS_COUNT_ROOT',data/'runs/random_cifar100_class_count_v1')).expanduser()
    ten=Path(os.environ.get('SDM_TEN_CLASS_ROOT',data/'runs/random_cifar100_10class_v1')).expanduser()
    return sweep,ten


def run_count(count, trials=range(1,6), display=print):
    sweep,ten=roots()
    freeze_class_count_manifest(sweep)
    mode=os.environ.get('SDM_RUN_MODE','benchmark')
    failed=[]
    old_root=os.environ.get('SDM_RUN_DIR')
    os.environ['SDM_RUN_DIR']=str(ten if count==10 else sweep)
    try:
        for trial in trials:
            folder=(ten if count==10 else sweep/f'K_{count:02d}')/f'trial_{trial:02d}'/mode
            try:
                namespace={'__name__':'__main__','display':display}
                for cell in build_count(trial,count)['cells']:
                    if cell['cell_type']=='code':
                        print(f'K={count}, trial={trial}: {cell["id"]}',flush=True)
                        exec(compile(''.join(cell['source']),f'K{count}_trial{trial}:{cell["id"]}','exec'),namespace)
            except Exception as exc:
                folder.mkdir(parents=True,exist_ok=True)
                (folder/'experiment_metadata.json').unlink(missing_ok=True)
                (folder/'failure.json').write_text(json.dumps({'class_count':count,'trial':trial,'error':str(exc)},indent=2))
                failed.append((count,trial));traceback.print_exc()
            finally:
                namespace=None
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
    finally:
        if old_root is None:os.environ.pop('SDM_RUN_DIR',None)
        else:os.environ['SDM_RUN_DIR']=old_root
    return failed


def verified_precision(folder, trial, classes, mode, *, exclude_test_indices=()):
    """Reconcile saved results, optionally appending metrics on a screened cohort."""
    import pandas as pd

    table = pd.read_csv(folder / 'precision_summary.csv')
    if len(table) != len(METHODS) or set(table.method) != set(METHODS) or not (table.trial == trial).all():
        raise ValueError(f'Invalid summary methods or trial: {folder}')

    suffix = 'smoke' if mode == 'smoke' else 'full'
    pairs = (('test_index', 'dataset_indices'), ('true_class_id', 'targets'),
             ('predicted_class_id', 'predictions'))
    mask_columns = {
        'temperature_25_target95': 'standard_25_temperature_target95_admitted',
        'temperature_100_target95': 'enlarged_100_temperature_target95_admitted',
        'sdm_25_hr': 'standard_25_hr_admitted',
        'sdm_100_hr': 'enlarged_100_hr_admitted',
    }
    individual = pd.read_csv(folder / f'test_individual_results_{suffix}.csv.gz', usecols=[
        *(column for column, _ in pairs), 'original_true_class_id', 'original_predicted_class_id',
        *mask_columns.values(),
    ])
    with np.load(folder / 'test_outputs.npz', allow_pickle=False) as saved:
        if any(not np.issubdtype(saved[key].dtype, np.integer)
               or not np.array_equal(individual[column].to_numpy(), saved[key]) for column, key in pairs):
            raise ValueError(f'Per-image results disagree with saved test outputs: {folder}')
        indices, labels, predictions = (saved[key] for _, key in pairs)

    per_class = 2 if mode == 'smoke' else 100
    if (len(indices) != len(classes) * per_class or len(np.unique(indices)) != len(indices)
            or (indices < 0).any() or (indices >= 10_000).any()
            or (labels < 0).any() or (labels >= len(classes)).any()
            or (predictions < 0).any() or (predictions >= len(classes)).any()
            or not np.all(np.bincount(labels, minlength=len(classes)) == per_class)
            or not np.array_equal(classes[labels], individual.original_true_class_id)
            or not np.array_equal(classes[predictions], individual.original_predicted_class_id)):
        raise ValueError(f'Invalid selected-class test cohort: {folder}')

    masks = {'softmax_full': np.ones(len(labels), dtype=bool)}
    for method, column in mask_columns.items():
        mask = individual[column].to_numpy()
        if mask.dtype != bool:
            raise ValueError(f'Invalid admission mask for {method}: {folder}')
        masks[method] = mask
    by_method = table.set_index('method')
    for method, mask in masks.items():
        expected = precision_record(labels, predictions, mask)
        observed = by_method.loc[method, list(expected)].to_numpy(dtype=float)
        if not np.allclose(observed, list(expected.values()), rtol=1e-12, atol=1e-12, equal_nan=True):
            raise ValueError(f'Precision summary disagrees with per-image decisions for {method}: {folder}')
    if len(exclude_test_indices):
        keep = ~np.isin(indices, exclude_test_indices)
        if not np.isin(exclude_test_indices, indices).all() or not keep.any():
            raise ValueError(f'Screening indices do not define a nonempty saved test cohort: {folder}')
        screened = pd.DataFrame([
            {'method': method, **{f'screened_{key}': value for key, value in
                                  precision_record(labels[keep], predictions[keep], mask[keep]).items()}}
            for method, mask in masks.items()
        ])
        return table.merge(screened, on='method', validate='one_to_one')
    return table


def verify_benchmark_checkpoint(folder, metadata):
    """Require the saved full training run before accepting a finished trial."""
    import torch

    path = folder / 'best_checkpoint.pt'
    config = metadata['config']
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (metadata.get('status') != 'complete_benchmark'
            or config.get('epochs') != 20 or config.get('seed') != 42
            or config.get('model_name') != 'convnext_tiny_imagenet1k_v1'
            or checkpoint.get('config') != config or not checkpoint.get('training_complete')
            or not checkpoint.get('model_state_dict')
            or checkpoint.get('completed_epochs') != 20
            or [row['epoch'] for row in checkpoint.get('history', [])] != list(range(1, 21))):
        raise ValueError(f'Expected the complete seed-42 ConvNeXt benchmark checkpoint: {path}')


def collect_counts(*, verify_full_training=False):
    import pandas as pd
    sweep,ten=roots()
    freeze_class_count_manifest(sweep)
    mode=os.environ.get('SDM_RUN_MODE','benchmark')
    status,frames,identities=[],[],[]
    for k in CLASS_COUNTS:
        for t in range(1,6):
            folder=(ten if k==10 else sweep/f'K_{k:02d}')/f'trial_{t:02d}'/mode
            path=folder/'experiment_metadata.json'
            if not path.exists():
                status.append({'class_count':k,'trial':t,'status':'failed' if (folder/'failure.json').exists() else 'missing/incomplete'})
                continue
            meta=json.loads(path.read_text())
            classes = class_ids(t, k)
            if meta['class_ids'] != classes.tolist() or meta['config']['run_mode'] != mode:
                raise ValueError(f'Class selections or mode differ for {path}')
            if meta['protocol'] != ('random10_v1' if k==10 else 'nested_class_count_v1'):
                raise ValueError(f'Incompatible SDM protocol: {path}')
            config={key:value for key,value in meta['config'].items()
                    if key not in ('trial','class_count','selection_seed','selected_class_ids','experiment_name')}
            identities.append(config)
            if any(c != identities[0] for c in identities):
                raise ValueError('Training settings differ across class counts/trials')
            table = verified_precision(folder, t, classes, mode)
            if verify_full_training:
                verify_benchmark_checkpoint(folder, meta)
            table['class_count']=k
            table['source_metadata']=str(path)
            frames.append(table)
            status.append({'class_count':k,'trial':t,'status':'complete' if mode=='benchmark' else 'smoke only'})
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(),pd.DataFrame(status))


def report(*, verify_full_training=False):
    import matplotlib.pyplot as plt
    from random_subset_experiments import plot_precision
    sweep,_=roots()
    mode=os.environ.get('SDM_RUN_MODE','benchmark')
    records,status=collect_counts(verify_full_training=verify_full_training)
    print(status.to_string(index=False))
    out=sweep/mode;out.mkdir(parents=True,exist_ok=True)
    status.to_csv(out/'run_status.csv',index=False)
    measured_counts = set(records['class_count']) if not records.empty else set()
    for count in set(CLASS_COUNTS) - measured_counts:
        (out / f'precision_K{count:02d}.png').unlink(missing_ok=True)
    if records.empty:
        (out / 'all_precision_results.csv').unlink(missing_ok=True)
        for size in (25, 100):
            (out / f'admission_alpha95_cal{size}.png').unlink(missing_ok=True)
            (out / f'class_count_summary_cal{size}.csv').unlink(missing_ok=True)
        print('No measured results yet.');return records,status
    records.to_csv(out/'all_precision_results.csv',index=False)
    for size in (25,100):
        subset=records.loc[records.method==f'sdm_{size}_hr']
        fig,summary=plot_class_count(subset,out/f'admission_alpha95_cal{size}.png',
            protocol_label=f'ConvNeXt + frozen SDM; {size} calibration images/class'+(' — SMOKE ONLY' if mode=='smoke' else ''))
        summary.to_csv(out/f'class_count_summary_cal{size}.csv',index=False)
        plt.show()
    # Companion precision figures retain undefined precision and admission counts.
    for k,group in records.groupby('class_count'):
        plot_precision(group,out/f'precision_K{int(k):02d}.png',title=f'{k} classes: precision and coverage'+(' — SMOKE ONLY' if mode=='smoke' else ''))
        plt.show()
    return records,status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts',type=int,nargs='+',choices=CLASS_COUNTS,default=list(CLASS_COUNTS))
    parser.add_argument('--trials',type=int,nargs='+',choices=range(1,6),default=list(range(1,6)))
    parser.add_argument('--mode',choices=['smoke','benchmark'],default='benchmark')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--ten-class-root',type=Path)
    parser.add_argument('--summary-only',action='store_true')
    parser.add_argument('--require-complete', action='store_true',
                        help='Require verified full training and test outputs for every benchmark trial.')
    args=parser.parse_args()
    if args.require_complete and args.mode != 'benchmark':
        parser.error('--require-complete requires benchmark mode.')
    os.chdir(ROOT)
    os.environ['SDM_RUN_MODE']=args.mode
    if args.offline:os.environ['SDM_DOWNLOAD']='0'
    if args.output_root:os.environ['SDM_CLASS_COUNT_ROOT']=str(args.output_root.expanduser().resolve())
    if args.ten_class_root:os.environ['SDM_TEN_CLASS_ROOT']=str(args.ten_class_root.expanduser().resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.show=lambda:plt.close('all')
    failed=[]
    if not args.summary_only:
        for count in args.counts:failed.extend(run_count(count,args.trials,display=lambda *args:None))
    _, status = report(verify_full_training=args.require_complete)
    if failed:raise SystemExit(f'Failed runs retained: {failed}')
    if args.require_complete:
        completed = int(status['status'].eq('complete').sum())
        if completed != len(status):
            raise SystemExit(f'Verified {completed} of {len(status)} benchmark trials. See run_status.csv.')
        print(f'Verified all {completed} benchmark trials.')


if __name__=='__main__':main()
