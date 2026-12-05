"""Build five CIFAR-100 subset notebooks and their campaign summary (#35)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'notebooks/random_cifar100_10class'


def cell(kind, identifier, text):
    result = {'cell_type': kind, 'id': identifier, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code': result.update(execution_count=None, outputs=[])
    return result


BOOTSTRAP = '''import sys
from pathlib import Path
REPO_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / "notebooks/random_subset_experiments.py").exists())
sys.path.insert(0, str(REPO_ROOT / "notebooks"))
from random_subset_experiments import (selected_classes, freeze_manifest, SelectedClasses,
    split_indices, precision_threshold, precision_record, plot_precision, aggregate_campaign,
    SELECTION_SEEDS, PROTOCOL)
'''


def build(trial):
    notebook = json.loads((ROOT / 'notebooks/04_cifar100_sdm_calibration_comparison.ipynb').read_text())
    cells = {c['id']: c for c in notebook['cells']}
    def put(identifier, text): cells[identifier]['source'] = text.splitlines(keepends=True)
    def get(identifier): return ''.join(cells[identifier]['source'])
    def replace(identifier, old, new):
        source = get(identifier)
        if old not in source: raise ValueError(f'Template changed: {identifier}: {old}')
        put(identifier, source.replace(old, new))
    for c in notebook['cells']:
        if c['cell_type'] == 'code':
            s = ''.join(c['source'])
            s = re.sub(r'\brange\(100\)', 'range(NUM_CLASSES)', s)
            s = s.replace('minlength=100', 'minlength=NUM_CLASSES').replace('number_of_classes=100', 'number_of_classes=NUM_CLASSES')
            s = s.replace('np.full(100,', 'np.full(NUM_CLASSES,').replace('in_features, 100)', 'in_features, NUM_CLASSES)')
            c.update(source=s.splitlines(keepends=True), outputs=[], execution_count=None, metadata={})
    put('c38adac3', f'''# Random CIFAR-100 subset: trial {trial} of 5

Issue #35. Randomly draw **10 distinct classes** from CIFAR-100 and train a fresh
ImageNet-pretrained ConvNeXt-Tiny classifier on those classes. Draw seed:
**{3500+trial}**. All five draws are fixed independently of outcomes. Overlap
between trials is allowed. Training and split seed remain 42 in all trials.

This is the same **frozen identity-adaptor SDM** experiment as notebook 04,
with 25/class and 100/class calibration tracks. It does not train an SDM adaptor.
All classes in the draw remain included, even if they block a reliable region.

Use **Restart Kernel and Run All** from this repository. The final cells plot
precision versus coverage and save precision, confidence intervals, counts, and
per-image results. Run `06_precision_summary.ipynb` after all five trials.

Default: 20 epochs, NVIDIA CUDA when available. `SDM_RUN_MODE=smoke` runs a small
pipeline check, never research evidence. `SDM_DOWNLOAD=0` requires cached CIFAR-100
and ImageNet weights. Results stay outside Git. A compatible completed checkpoint
is reused and interrupted training resumes at its last durable epoch.

**Interpretation:** these are exploratory selected-class tasks, not evidence of
reliability on the excluded 90 classes. Existing CIFAR-100 test results have already
been inspected. Retain all trials, do not select a winning subset as confirmation.
''')
    put('fecc0724', '''## Protocol

1. Freeze all five random draws before fitting. Use the same architecture and training settings.
2. Reserve 25 validation and 100 calibration images per selected class. Train on the remaining 375.
3. Fit SDM, temperatures and baseline admission thresholds on calibration only.
4. Evaluate the selected classes in the official test set only after all fits freeze.
5. Report micro precision (accuracy among accepted predictions) **with coverage and counts**.
   Empty admission means undefined precision, not zero or 100%. Recall counts abstentions as misses.

Full runs evaluate 1,000 test images per trial. Two trials can share classes/images,
so five trial results are not independent replicates. Seed 42 fixes optimization;
these runs explore class composition, not training-seed variability.

`SDM_RUN_DIR` is a campaign root. Each trial/mode gets a separate subdirectory.
Use a new root when changing the protocol. Source cells below come from notebook 04.
''')
    replace('7c87267e','RUN_MODE = os.environ', BOOTSTRAP + f'\nTRIAL = {trial}\nNUM_CLASSES = 10\nCLASS_IDS = selected_classes(TRIAL)\nDOWNLOAD = os.environ.get("SDM_DOWNLOAD", "1") != "0"\n\nRUN_MODE = os.environ')
    start = get('7c87267e').index('RUN_DIR = Path(')
    end = get('7c87267e').index('\nSMOKE =',start)
    source = get('7c87267e')
    put('7c87267e', source[:start]+'''CAMPAIGN_ROOT = Path(os.environ.get("SDM_RUN_DIR", DATA_DIR / "runs/random_cifar100_10class_v1")).expanduser()
freeze_manifest(CAMPAIGN_ROOT)
RUN_DIR = CAMPAIGN_ROOT / f"trial_{TRIAL:02d}" / RUN_MODE
DATA_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)
# An interrupted rerun must not leave an old completion marker.
(RUN_DIR / "experiment_metadata.json").unlink(missing_ok=True)
'''+source[end:])
    replace('7c87267e','MAX_EXPORT_BATCHES = 2 if SMOKE else None','MAX_EXPORT_BATCHES = None  # Smoke splits already retain two images of every class.')
    replace('7c87267e','EXPERIMENT_NAME = "calibration_25_vs_100"','EXPERIMENT_NAME = "random10_calibration_25_vs_100"')
    replace('7c87267e','    "run_mode": RUN_MODE,','    "run_mode": RUN_MODE,\n    "trial": TRIAL,\n    "selection_seed": SELECTION_SEEDS[TRIAL - 1],\n    "selected_class_ids": CLASS_IDS.tolist(),\n    "protocol_issue": 35,')
    replace('7c87267e','"calibration_images_per_class": [25, 100]','"calibration_images_per_class": [1, 2] if SMOKE else [25, 100]')
    put('a44d9346','''## Disjoint splits within the selected classes

The split RNG uses the original CIFAR-100 class ID, so a class shared by two
trials keeps the same training/calibration/validation membership. All saved
indices refer to the original CIFAR-100 split. Labels remap to 0–9 in sorted
original-class order. Test data are not loaded here.
''')
    source = get('6797cc1c')
    start = source.index('train_aug_base =')
    end = source.index('loader_options =',start)
    put('6797cc1c',source[:start]+'''train_aug_base = SelectedClasses(datasets.CIFAR100(DATA_DIR, train=True, download=DOWNLOAD, transform=train_transform), CLASS_IDS)
train_eval_base = SelectedClasses(datasets.CIFAR100(DATA_DIR, train=True, download=False, transform=eval_transform), CLASS_IDS)
targets = train_aug_base.targets
parts = split_indices(targets, CLASS_IDS, seed=SEED, smoke=SMOKE)
train_indices, validation_indices = parts["train"], parts["validation"]
calibration_25_indices, calibration_100_indices = parts["standard"], parts["enlarged"]
np.savez_compressed(RUN_DIR / "split_indices.npz", **parts, original_class_ids=CLASS_IDS)
selection = {"trial": TRIAL, "selection_seed": SELECTION_SEEDS[TRIAL-1],
             "class_ids": CLASS_IDS.tolist(), "class_names": train_aug_base.classes}
(RUN_DIR / "selected_classes.json").write_text(json.dumps(selection, indent=2))
display(pd.DataFrame({"original_class_id": CLASS_IDS, "class_name": train_aug_base.classes}))
assert set(calibration_25_indices) <= set(calibration_100_indices)
assert not set(train_indices) & set(validation_indices)
assert not set(train_indices) & set(calibration_100_indices)
assert not set(validation_indices) & set(calibration_100_indices)
'''+source[end:])
    replace('1e00ebcf','model = convnext_tiny(weights=weights)','''model = convnext_tiny(weights=weights if DOWNLOAD else None)
if not DOWNLOAD:
    cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not cached.is_file():
        raise FileNotFoundError(f"Offline ImageNet weights missing: {cached}")
    model.load_state_dict(torch.load(cached, map_location="cpu", weights_only=True))''')
    source = get('463f20b7');start=source.index('# The enlarged loader');end=source.index('calibration_sets =',start)
    put('463f20b7',source[:start]+'''standard_mask = np.isin(calibration_100_indices, calibration_25_indices)
np.savez_compressed(RUN_DIR / "reference_outputs.npz", **reference, dataset_indices=train_indices)
np.savez_compressed(RUN_DIR / "calibration_outputs.npz", **calibration_all, dataset_indices=calibration_100_indices)
'''+source[end:])
    source = get('temperature-scaling-fit')
    put('temperature-scaling-fit',source+'''
# Freeze comparable 95%-target softmax rules before loading test data.
for name, track in tracks.items():
    arrays = calibration_sets[name]
    cal_probs = temperature_probabilities(arrays["logits"], track["temperature_fit"]["temperature"])
    track["softmax_threshold"] = precision_threshold(cal_probs.max(axis=1), arrays["predictions"] == arrays["targets"], TARGET_ALPHA)
''')
    replace('85ef06d2','test_base = datasets.CIFAR100(DATA_DIR, train=False, download=True, transform=eval_transform)\ntest_loader = DataLoader(test_base, shuffle=False, **loader_options)', '''test_base = SelectedClasses(datasets.CIFAR100(DATA_DIR, train=False, download=DOWNLOAD, transform=eval_transform), CLASS_IDS)
test_indices = np.flatnonzero(test_base.targets >= 0)
if SMOKE:
    test_indices = np.concatenate([np.flatnonzero(test_base.targets == c)[:2] for c in range(NUM_CLASSES)])
test_loader = DataLoader(Subset(test_base, test_indices), shuffle=False, **loader_options)''')
    replace('85ef06d2','test_embeddings =', 'np.savez_compressed(RUN_DIR / "test_outputs.npz", **test, dataset_indices=test_indices)\ntest_embeddings =')
    replace('ee85a9a4','"test_index": np.arange(len(test["targets"]))','"test_index": test_indices,\n    "original_true_class_id": CLASS_IDS[test["targets"]],\n    "original_predicted_class_id": CLASS_IDS[test["predictions"]]')
    replace('ee85a9a4','"split_sizes": {"train_reference": 37_500, "validation": 2_500, "standard_calibration": 2_500, "enlarged_calibration": 10_000, "test": 10_000}', '"split_sizes": {"train_reference": len(train_indices), "validation": len(validation_indices), "standard_calibration": len(calibration_25_indices), "enlarged_calibration": len(calibration_100_indices), "test": len(test_indices)}')
    # Adapt explanatory prose, without changing the nominal 100/class track.
    for c in notebook['cells']:
        if c['cell_type']=='markdown':
            text=''.join(c['source']).replace('all 100 classes','all 10 selected classes').replace('100-class','10-class').replace('](../third_party/', '](../../third_party/')
            c['source']=text.splitlines(keepends=True)
    notebook['cells'] += [cell('markdown','subset-precision-intro','''## Precision plots for this draw

The first plot ranks all five confidence methods, using whole tied-score groups.
These test curves describe observed tradeoffs, not thresholds fitted on test.
The second plot compares frozen admission rules, with coverage and admitted counts.
The temperature baselines use their own calibration-only 95% target rule, so their
coverages need not match SDM. Micro precision equals accepted accuracy.
'''),cell('code','subset-precision-plots','''fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
for method, (coverage, risk) in curves.items():
    ax.plot(coverage[1:], 1-risk[1:], label=method)
ax.axhline(TARGET_ALPHA, color="grey", linestyle="--")
ax.set(xlabel="Coverage", ylabel="Micro precision (accepted accuracy)", ylim=(0, 1.02),
       title=f"Trial {TRIAL}: precision versus coverage" + (" — SMOKE ONLY" if SMOKE else ""))
ax.legend(fontsize=8)
fig.savefig(RUN_DIR / "precision_coverage.png", dpi=160)
plt.show()

admission_masks = {"softmax_full": np.ones(len(test_indices), dtype=bool)}
for name, size in (("standard_25", 25), ("enlarged_100", 100)):
    track = tracks[name]
    admission_masks[f"temperature_{size}_target95"] = track["test_temperature_probabilities"].max(axis=1) >= track["softmax_threshold"]
    admission_masks[f"sdm_{size}_hr"] = track["test_hr_admitted"]
    individual[f"{name}_temperature_target95_admitted"] = admission_masks[f"temperature_{size}_target95"]
precision_summary = pd.DataFrame([
    {"trial": TRIAL, "method": method, **precision_record(test["targets"], test["predictions"], mask)}
    for method, mask in admission_masks.items()
])
precision_summary.to_csv(RUN_DIR / "precision_summary.csv", index=False)
individual.to_csv(individual_path, index=False, compression="gzip")
display(precision_summary)
fig = plot_precision(precision_summary, RUN_DIR / "precision_comparison.png",
                     title=f"Trial {TRIAL}: frozen admission rules" + (" — SMOKE ONLY" if SMOKE else ""))
plt.show()
# Completion marker is written only after every output succeeds.
metadata.update(protocol=PROTOCOL, **selection,
                status="pipeline_check" if SMOKE else "complete_benchmark",
                softmax_thresholds={name: track["softmax_threshold"] if np.isfinite(track["softmax_threshold"]) else None
                                    for name, track in tracks.items()})
(RUN_DIR / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2))
(RUN_DIR / "failure.json").unlink(missing_ok=True)
''')]
    return notebook


def summary():
    return {'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[
        cell('markdown','summary-intro','''# Five random 10-class CIFAR-100 experiments: precision comparison

Run the five trial notebooks first. This notebook does not train or choose classes.
It shows **all five trial statuses**, including missing/failed runs, and aggregates
completed trials with identical configurations. Never silently discard a failed draw.

Precision is micro precision (accepted accuracy), shown with descriptive 95% Wilson
intervals. Coverage and admitted counts appear below it. Empty admissions have
undefined precision and are labeled “none”. Trials overlap in classes and test images,
so these are not five independent samples for a pooled significance claim.
'''),cell('code','summary-setup',BOOTSTRAP+'''
import os
import pandas as pd
import matplotlib.pyplot as plt
MODE = os.environ.get("SDM_RUN_MODE", "benchmark")
DATA_DIR = Path(os.environ.get("SDM_DATA_DIR", Path.home()/".cache/sdm-vision-reliability")).expanduser()
CAMPAIGN_ROOT = Path(os.environ.get("SDM_RUN_DIR", DATA_DIR/"runs/random_cifar100_10class_v1")).expanduser()
results, status = aggregate_campaign(CAMPAIGN_ROOT, MODE)
display(status)
print(status.to_string(index=False))
selections = pd.DataFrame([{"trial": i, "original_class_ids": selected_classes(i).tolist()} for i in range(1,6)])
display(selections)
'''),cell('code','summary-plot','''if results.empty:
    print("No completed results. Run trials 1–5 first; no precision values are fabricated.")
else:
    display(results)
    results.to_csv(CAMPAIGN_ROOT/f"precision_summary_{MODE}.csv", index=False)
    missing = status.loc[~status.status.isin(["complete", "smoke only"]), "trial"].tolist()
    title = "Five random CIFAR-100 subsets" + (" — SMOKE ONLY" if MODE == "smoke" else "")
    if missing:
        title += f" (incomplete: trials {missing})"
    fig = plot_precision(results, CAMPAIGN_ROOT/f"precision_comparison_{MODE}.png", title=title)
    plt.show()
'''),cell('markdown','summary-interpretation','''## Interpretation

A successful HR region needs both high precision and useful nonzero coverage.
Compare SDM with the calibration-fitted temperature baselines and per-trial
precision–coverage curves. Report all five subsets, not just a favorable one.
Random selection avoids deliberately removing known hard classes, but these are
still restricted ten-class tasks. No excluded-class or shift reliability is measured.
''')]}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for trial in range(1,6):
        (DEST/f'{trial:02d}_random10_trial_{trial}.ipynb').write_text(json.dumps(build(trial),indent=1)+'\n')
    (DEST/'06_precision_summary.ipynb').write_text(json.dumps(summary(),indent=1)+'\n')


if __name__=='__main__': main()
