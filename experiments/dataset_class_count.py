"""Matched nested-class experiment using frozen ImageNet features and fresh K-way heads."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision import datasets, models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from benchmark_datasets import DATASETS, load_dataset
from shift_metrics import metric_functions

NAMES = {"mnist": "MNIST", "kmnist": "KMNIST", "fashion_mnist": "Fashion-MNIST",
         "emnist_balanced": "EMNIST Balanced", "cifar100": "CIFAR-100"}
COUNTS = (2, 3, 4, 5, 10, 25)
SEEDS = range(3501, 3506)
ASSETS = ROOT / "docs/assets/dataset-class-count"


def load_images(key, cache, train):
    if key == "cifar100":
        return datasets.CIFAR100(cache, train=train, download=False)
    return load_dataset(DATASETS[key], cache / "datasets", train=train, transform=None, download=False)


@torch.inference_mode()
def extract(model, images, indices, key, device):
    features = []
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    scale = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    for ids in np.array_split(indices, (len(indices) + 127) // 128):
        x = torch.as_tensor(images[ids], device=device).float() / 255
        if x.ndim == 3:
            x = x[:, None]
            if key == "emnist_balanced":
                x = x.transpose(2, 3)
        else:
            x = x.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(96, 96), mode="bicubic", align_corners=False, antialias=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            features.append(model((x.clamp(0, 1) - mean) / scale).float().cpu())
    return torch.cat(features)


def prepare(key, cache, model, device):
    train = load_images(key, cache, True)
    test = load_images(key, cache, False)
    labels = np.asarray(train.targets)
    total = len(train.classes)
    orders = [np.random.default_rng(seed).permutation(total) for seed in SEEDS]
    max_k = max(k for k in COUNTS if k <= total)
    needed = np.unique([order[:max_k] for order in orders])
    train_ids, calibration_ids = [], []
    for label in needed:
        rng = np.random.default_rng(np.random.SeedSequence([42, int(label)]))
        ids = rng.choice(np.flatnonzero(labels == label), size=475, replace=False)
        train_ids.extend(ids[:375])
        calibration_ids.extend(ids[375:])
    test_ids = np.flatnonzero(np.isin(test.targets, needed))
    parts = []
    for source, ids in [(train, train_ids), (train, calibration_ids), (test, test_ids)]:
        parts.append((extract(model, source.data, np.asarray(ids), key, device),
                      np.asarray(source.targets)[ids]))
    return orders, parts


def train_head(features, labels, count):
    torch.manual_seed(42)
    head = torch.nn.Linear(features.shape[1], count).to(features.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.01)
    targets = torch.as_tensor(labels, device=features.device)
    for _ in range(100):
        optimizer.zero_grad()
        F.cross_entropy(head(features), targets).backward()
        optimizer.step()
    return head


@torch.no_grad()
def signals(head, reference, reference_labels, query):
    logits = head(query)
    pred = logits.argmax(1)
    ref_pred = head(reference).argmax(1)
    labels = torch.as_tensor(reference_labels, device=reference.device)
    q, nearest = [], []
    for start in range(0, len(query), 256):
        distances = torch.cdist(query[start:start+256], reference)
        # Each class has 375 reference images. The 376th neighbor must break a perfect run.
        values, indices = distances.topk(376, largest=False)
        matches = (labels[indices] == ref_pred[indices]) & (labels[indices] == pred[start:start+256, None])
        q.append(matches.cumprod(dim=1).sum(dim=1))
        nearest.append(values[:, 0].square())
    return logits.cpu().numpy(), pred.cpu().numpy(), torch.cat(q).float().cpu().numpy(), torch.cat(nearest).cpu().numpy()


def evaluate(parts, classes, api, device):
    blocks = []
    for x, y in parts:
        mask = np.isin(y, classes)
        blocks.append((x[mask].to(device), np.searchsorted(classes, y[mask])))
    (ref, labels), (cal, cal_y), (test, test_y) = blocks
    head = train_head(ref, labels, len(classes))
    cz, cp, cq, cd = signals(head, ref, labels, cal)
    tz, tp, tq, td = signals(head, ref, labels, test)
    results = []
    for budget in (25, 100):
        mask = np.concatenate([np.flatnonzero(cal_y == i)[:budget] for i in range(len(classes))])
        cdfs = api["build_class_distance_cdfs"](cd[mask], cq[mask], cal_y[mask], len(classes))
        def scores(logits, pred, q, distance):
            d = api["conservative_distance_quantile"](distance, cdfs)
            probabilities = api["sdm_activation"](logits, q, d)
            similarity = api["rescaled_similarity"](q, probabilities[np.arange(len(q)), pred])
            return probabilities, similarity
        probs, sim = scores(cz[mask], cp[mask], cq[mask], cd[mask])
        region = api["fit_high_reliability_region"](probs, sim, cal_y[mask])
        probs, sim = scores(tz, tp, tq, td)
        admit = api["apply_high_reliability_region"](probs, sim, tp, region)
        correct = tp == test_y
        results.append(dict(budget=budget, tested=len(test_y), admitted=int(admit.sum()),
                            correct=int(correct.sum()), correct_admitted=int(correct[admit].sum())))
    return results


def run(cache, output):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[-1] = torch.nn.Identity()
    model.to(device).eval()
    api = metric_functions()
    rows = []
    for key in NAMES:
        print(f"Extracting {key} features", flush=True)
        orders, parts = prepare(key, cache, model, device)
        completed = {}
        for seed, order in zip(SEEDS, orders):
            for count in COUNTS:
                if count > len(order):
                    continue
                classes = tuple(sorted(map(int, order[:count])))
                if classes not in completed:
                    completed[classes] = evaluate(parts, np.array(classes), api, device)
                for result in completed[classes]:
                    rows.append(dict(dataset=key, seed=seed, classes=classes, **result))
        print(f"Completed {key}", flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(rows, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache/sdm-vision-reliability")
    parser.add_argument("--output", type=Path, default=ASSETS/"draws.json")
    args = parser.parse_args()
    run(args.cache, args.output)
