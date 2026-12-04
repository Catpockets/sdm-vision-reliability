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

## Bursty arrivals

On the shared Mac, with batches capped at eight and the mean arrival rate at
750 requests/s, temperature routing beat standard-only p95 in all three burst
repeats and in zero periodic repeats. Compact-only was faster in all three
burst repeats. Neither cascade beat both standalone paths in any of the 18
burst comparisons across rates, batch settings, and repeats. Every cascade
skipped the same 22 of 128 standard calls in every stream.

Ranges below are the minimum and maximum per-repeat p95 in milliseconds with
a batch cap of eight. The batch-cap-one runs are in the export.

| Mean arrivals/s | Requests per burst | Compact only | Standard only | SDM cascade | Temperature cascade |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 1 | 20.22–227.60 | 23.63–82.09 | 38.37–2,317.32 | 32.24–35.91 |
| 60 | 8 | 18.72–276.28 | 38.57–66.94 | 41.34–230.99 | 36.33–288.10 |
| 240 | 1 | 18.24–948.37 | 167.95–1,208.80 | 43.05–1,270.69 | 432.43–1,086.72 |
| 240 | 8 | 15.37–68.00 | 104.80–780.63 | 255.30–658.14 | 446.97–636.63 |
| 750 | 1 | 66.75–168.29 | 87.88–612.26 | 368.32–1,383.27 | 301.36–1,597.32 |
| 750 | 8 | 42.01–177.95 | 410.82–920.79 | 722.61–1,540.68 | 278.90–917.81 |

At 240 requests/s, all four paths averaged eight requests per batch in each
burst repeat. At 750 requests/s, measuring from the scheduled arrival instead
of submission preserved the temperature-versus-standard result in all six
cap-eight streams for each path. The smallest temperature win was about
3 ms. The maximum producer slip was 50.60 ms, and wall-clock and
performance-counter durations differed by at most 0.067 ms. Concurrent work
on this host and large differences in service time across repeats limit what
these results establish about batching alone. These timings describe a loaded
host and use PyTorch 2.14.1, while the earlier controlled run above used
PyTorch 2.15.0. [Per-stream summaries](assets/pathmnist/burst-fill-mps.json),
[request timings](assets/pathmnist/burst-fill-mps.csv.gz)

### Requests completed by a deadline

At 750 requests/s with eight-request bursts and an eight-request batch cap,
the counts below give completions within 100 ms of the **scheduled** arrival.
Each stream contains 128 requests. Measuring from the schedule includes producer
delay as well as time in the queue and inference.

| Repeat | Compact only | Standard only | SDM cascade | Temperature cascade |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0 | 16 | 40 |
| 2 | 40 | 0 | 0 | 0 |
| 3 | 48 | 0 | 56 | 16 |

In repeat 3, temperature had lower p95 than SDM, and SDM completed 40 more
requests within 100 ms. In repeat 2, temperature beat standard-only on p95
and both completed zero requests by the deadline. These are illustrative
deadlines on the measured streams. The checkpoint-free evidence collector
reconciles p95 with the raw timestamps and reports per-stream completion counts
at both 50 and 100 ms. [Reconciled evidence](assets/pathmnist-paper-evidence.json)

### Burst protocol and reproduction

The follow-up interleaves periodic streams and bursts of eight requests at
each mean arrival rate. Both profiles submit requests one at a time. Within
a burst the arrival rate is four times the mean, with a quiet interval before
the next burst. Each eight-request cycle has the same scheduled duration in
both profiles. The 8 ms deadline is unchanged, so a burst can fill a batch
early only if its arrivals and the worker's availability permit it.

```bash
caffeinate -i python scripts/benchmark_pathmnist_arrivals.py \
  --data /path/to/pathmnist.npz --runs /path/to/run-root \
  --device mps --patches 128 --repeats 3 --rates 60 240 750 \
  --burst-sizes 1 8 --output /path/to/fresh-output
```

The repeat order is randomized across both profiles, with the same 128
patches, checkpoint pair and frozen route decisions in every stream.
