# PathMNIST batch-fill latency

## Results

With one-by-one arrivals, the batch wait cost time at low load and reduced
backlog at high load. Neither routing method beat both standalone paths in
either repeat at any tested rate and batch setting.

The table shows the range of per-repeat p95 latency in milliseconds. Each
repeat used the same 128 held-out patches on Apple M5 Max MPS. Both cascades
skipped 22 of 128 standard-model calls on every stream (17.2%).

| Arrivals/s | Batch cap | Compact only | Standard only | SDM cascade | Temperature cascade |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 1 | 7.08–7.90 | 7.73–9.12 | 12.08–12.93 | 11.57–11.83 |
| 60 | 8 | 14.40–17.39 | 17.82–19.49 | 19.75–20.72 | 20.55–20.87 |
| 240 | 1 | 4.38–4.68 | 6.08–19.34 | 53.79–89.29 | 70.79–111.85 |
| 240 | 8 | 13.42–15.32 | 15.22–15.62 | 17.61–19.73 | 18.87–20.24 |
| 750 | 1 | 130.01–175.85 | 121.06–124.51 | 403.79–1,094.88 | 425.56–626.67 |
| 750 | 8 | 11.74–12.07 | 13.68–36.21 | 42.37–42.92 | 14.74–36.48 |

At 60 arrivals/s, the average dispatch batch size was one for all four paths
even with cap eight. The measured p95 fill time was about 10 ms under the
8 ms timeout, including the worker's wakeup delay. At 750 arrivals/s,
larger batches cut the time queued behind previous work for both cascades.
Temperature beat batched standard-only in one of the two high-rate repeats.
The order reversed in the other repeat.

The initial CPU and MPS sweeps had large latency spikes while the machine
was repeatedly sleeping and waking. The table uses the subsequent MPS rerun
with a temporary idle-sleep hold. In that rerun, the largest difference
between wall-clock and performance-counter duration across streams was
0.076 ms, and the maximum producer slip was 4.73 ms. The results cover one
machine, one model pair, one calibration draw, and periodic arrivals.
All 6,144 controlled-run predictions and fallback flags matched the saved
decisions. [Per-stream summaries](assets/pathmnist/batch-fill-mps.json),
[request timings](assets/pathmnist/batch-fill-mps.csv.gz)

## Protocol

A producer thread submitted patches one at a time at fixed intervals,
independent of inference. One worker ran either immediate inference or batches
of up to eight. A batch dispatches when it fills or the oldest request has
waited 8 ms. If the worker is still busy at that deadline, it drains ready
requests up to the cap when it becomes free. All requests in a batch complete
when the selected path returns its predictions.

The four paths used the checkpoints and frozen calibration policy from the
[single-request benchmark](pathmnist-single-request-latency.md). All paths saw
the same held-out patches in the same order. Execution order across configurations
was shuffled in both repeats. Timings begin at producer submission and end at
the host-visible prediction. The export also records each scheduled arrival,
actual submission, dispatch and completion. It reports producer delay, time
blocked behind the previous batch, batch-fill time and inference time separately.

## Reproduce

```bash
python scripts/benchmark_pathmnist_arrivals.py \
  --data /path/to/pathmnist.npz --runs /path/to/run-root \
  --device mps --patches 128 --repeats 2 --rates 60 240 750 \
  --output /path/to/fresh-output
```

The timer includes raw-patch preprocessing, actual inference, routing,
fallback inference, and queueing on the same host. Network and disk I/O are
outside the timing boundary. Every prediction and fallback decision must
match the stored batched results before the runner writes its report.
