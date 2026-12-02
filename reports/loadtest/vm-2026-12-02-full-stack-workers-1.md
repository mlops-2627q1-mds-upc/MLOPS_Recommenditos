# Load test: vm-2026-12-02-full-stack-workers-1

VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.

- Started 2026-12-02T16:29:06+00:00 against `http://localhost:8080` from `shazam` (1 logical CPUs).
- Target rate 20 requests/s for 300 s, 80 Locust users.
- Load average (1, 5, 15 min) before: [0.03, 0.05, 0.07], after: [1.42, 0.81, 0.4].
- Achieved 20.30 of 20 requests/s (yes, at least 95 % of the target, NFR-03).
- API image `ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:ed44ebc1c8d1`, 1 worker(s).

## Latency and errors (Locust, client side)

| Endpoint | Requests | Req/s | Errors (< 1 %) | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|
| /v1/predict | 3693 | 12.31 | 0.00 % (yes) | 63 | 180 (yes, target 250) | 290 |
| /v1/comparables | 1190 | 3.97 | 0.00 % (yes) | 5 | 20 (yes, target 300) | 29 |
| /v1/price-range | 1208 | 4.03 | 0.00 % (yes) | 52 | 160 (yes, target 300) | 290 |
| Aggregated | 6091 | 20.30 | 0.00 % (yes) | 53 | 160 | 270 |

## Share of answers within NFR-02's targets (`/metrics`, server side)

| Endpoint | Answers | Within 250 ms | Within 300 ms |
|---|---|---|---|
| /v1/comparables | 1190 | 100.00 % | 100.00 % |
| /v1/predict | 3693 | 98.10 % | 99.21 % |
| /v1/price-range | 1208 | 98.51 % | 99.25 % |

## API container (`docker stats`, NFR-04)

- Memory: max 306 MiB, mean 292 MiB (yes, below 1 GB), 120 samples.
- CPU: mean 59 %, max 89 % (100 % is one core).

## Locust process (psutil)

- CPU: mean 3 %, max 34 % (100 % is one core), on the machine it ran on.

## Energy (CodeCarbon, whole machine, NFR-10)

- Method: cpu_load, Intel Core Processor (Broadwell, no TSX, IBRS), TDP 4 W; `machine` tracking mode, power integrated every 15 s.
- Of the run's energy, CPU 499 J and RAM 3020 J, the RAM part CodeCarbon's constant power; the figure above the idle baseline leaves that constant out.
- Run: 3519 J over 302 s (11.7 W), 0.578 J per request.
- Idle baseline: 10.4 W over 60 s; above it, 0.061 J per request.

## Prediction log (NFR-03)

- 6091 successful valuations; the log gained 6091 records.
- Missing 0, unexpected 0, duplicated 0.
- Exactly one record per successful request: **yes**.
