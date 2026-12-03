# Single-request latency for PathMNIST triage

Skipping standard-model calls did not reduce latency in this benchmark.
SDM skipped 183 of 1,536 standard-model calls (11.9%) and frozen temperature
routing skipped 225 (14.6%). Both cascades had higher median and p95 latency
than standard-only on CPU and MPS.

| Device | Mode | Standard calls | Mean (ms) | p50 (ms) | p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| MPS | Compact only | 0 | 2.04 | 1.93 | 2.56 |
| MPS | Standard only | 1,536 | 2.39 | 2.24 | 3.09 |
| MPS | SDM cascade | 1,353 | 4.21 | 4.14 | 5.61 |
| MPS | Temperature cascade | 1,311 | 4.03 | 4.09 | 5.47 |
| CPU | Compact only | 0 | 1.61 | 1.54 | 2.28 |
| CPU | Standard only | 1,536 | 5.20 | 5.01 | 6.54 |
| CPU | SDM cascade | 1,353 | 6.18 | 6.41 | 8.34 |
| CPU | Temperature cascade | 1,311 | 6.03 | 6.39 | 8.43 |

Compact-only classified 415 of the 512 sampled patches correctly. The other
three modes each classified 393 correctly. All 12,288 measured predictions
and standard-model call flags matched the saved batched decisions.

## Measurement boundary

The benchmark uses training seed 42 from the [compact-model experiment](pathmnist-compact-cascade.md)
and the frozen 50-label-per-class target-center policies from calibration draw 110.
The temperature control matched local SDM's admission budget on calibration. The realized
test call counts differed.

We sampled 512 held-out patches once and timed three passes per device, after
32 warmup requests per mode. Each patch ran through every mode. The starting mode
rotated across requests and repeats. The clock starts with a raw 28-pixel RGB patch
in host memory and includes padding, cropping, normalization, model inference,
routing and any standard fallback. It stops when the predicted label and
standard-model call flag are available on the host. SDM caches the normalized
neighbor bank and squared norms, and skips neighbor search for classes with
no local gate. The checkpoint, reference embeddings and policy are loaded
before warmup.

The measurements come from one Apple M5 Max on battery power with PyTorch 2.15.0.
CPU inference used two PyTorch threads. Each mode finished one request before
starting another, with no batch-fill delay, network or disk I/O in the timing.

## Reproduce

Use the checkpoint and results directories created by the
[compact-model and standard-model runs](pathmnist-compact-cascade.md).

```bash
python scripts/benchmark_pathmnist_live.py \
  --data /path/to/pathmnist.npz --runs /path/to/run-root \
  --device mps --patches 512 --repeats 3 --output /path/to/fresh-output
```

The benchmark checks every prediction and fallback decision against the held-out
records before publishing timing results. Both exports contain the paired
request timings and route decisions. [MPS summary](assets/pathmnist/live-single-mps.json),
[MPS requests](assets/pathmnist/live-single-mps.csv.gz),
[CPU summary](assets/pathmnist/live-single-cpu.json),
[CPU requests](assets/pathmnist/live-single-cpu.csv.gz)

The [batch-fill follow-up](pathmnist-batch-fill-latency.md) adds a live producer
and measures queueing at three arrival rates.
