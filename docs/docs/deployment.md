Deployment
==========

The API runs as a Docker Compose stack: the API image, which holds the serving runtime and one model bundle, nginx in front of it, and the monitoring beside them: Prometheus, cAdvisor, node-exporter, Alertmanager, Grafana, and the drift job ([Monitoring](monitoring.md)).
The same stack runs on a laptop and on the FIB Virtech VM ([EDN-87](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
This page says what the stack guarantees, how to run it locally, how CI builds and publishes the image, what the VM is, how to set up a fresh VM and deploy to it, and the checklist that was run on the VM.
Milestone 5 adds CI/CD, the image scan and the hardening on top of this stack ([Continuous delivery](#continuous-delivery), [What M5 adds](#what-m5-adds)).

The VM is described in [The VM](#the-vm), with the facts verified on it on 2026-10-30 ([#134](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/134)).

## The stack

```
client --HTTP--> proxy (nginx, host port 8080, on a laptop and on the VM)
                   |-- /feedback, /metrics: 403, never forwarded
                   '-- everything else --> api:8000 (uvicorn, one model bundle,
                                                and the web page for a browser at /)
                                          only reachable inside the Compose network

prometheus --scrapes every 15 s--> api:8000/metrics, cadvisor:8080 (per container),
                                   node-exporter:9100 (the host), alertmanager, grafana, itself
           |-- firing alerts --> alertmanager --webhook--> the team's Discord
           no published port: inside the Compose network only

you --SSH tunnel--> grafana (host port 3000 on 127.0.0.1 only) --queries--> prometheus
```

| File | What it is |
|------|------------|
| `Dockerfile`, `.dockerignore` | The API image |
| `deploy/compose.yaml` | The stack: the API, the proxy, and the resource monitoring |
| `deploy/nginx.conf` | The proxy's configuration |
| `deploy/prometheus/prometheus.yml` | What Prometheus scrapes ([Monitoring](monitoring.md#resource-monitoring)) |
| `deploy/prometheus/rules/`, `deploy/prometheus/tests/` | The alerting rules and their unit tests ([Alerts](monitoring.md#alerts)) |
| `deploy/alertmanager/` | Where the alerts go, the team's Discord, and the message's template ([Alerts](monitoring.md#alerts)) |
| `deploy/grafana/` | Grafana's provisioned data source and dashboard ([Grafana](monitoring.md#grafana)) |
| `deploy/stack.Dockerfile`, `deploy/.dockerignore` | The stack image: the stack files of one commit, which travel with its release |
| `deploy/.env.template` | The template of the stack's `.env` on the VM |
| `deploy/bootstrap.sh` | Prepares a fresh VM |
| `deploy/deploy.sh` | Runs one release on the VM, the API image and the stack files of a commit, and puts the previous one back if it fails |
| `tests/integration/` | The integration suite: tests a running stack through its proxy (`make test-integration`, `make smoke`) |

What each part guarantees:

- **The image** installs `[project] dependencies` from `uv.lock` and nothing else ([EDN-47](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)), following the multi-stage pattern of [uv's Docker guide](https://docs.astral.sh/uv/guides/integration/docker/).
  The [web page](web-ui.md) is part of the `recommenditos` package, so it ships in the image, reaches the VM with every deploy and goes back with every rollback, and nginx needs no change for it.
  It copies `models/lgbm-basic` unchanged, so `/health` reports the hash `dvc.lock` records for that directory (FR-12, EDN-08); `--build-arg MODEL_VARIANT=lgbm-extended` builds it with another bundle.
  It also copies FR-09's comparables index, `data/processed/comparables.parquet`, to `/app/models/comparables.parquet` beside the bundle, where `RECOMMENDITOS_COMPARABLES_FILE` points the API, and `/health` reports the md5 `dvc.lock` records for that file as the index's version.
  The API runs as the unprivileged user 10001, and the image's `HEALTHCHECK` runs `recommenditos/api/healthcheck.py`, copied to `/app/healthcheck.py`, which asks `/health` with Python's `urllib`, so the image needs no curl.
  It runs as a script with `python -I -S`, so a probe imports neither the package's `__init__` nor anything from site-packages: that halves its CPU time, which matters at one probe every 5 s.
  It starts with `python -m recommenditos.api`, which empties `PROMETHEUS_MULTIPROC_DIR` (`/tmp/prometheus`, a tmpfs in Compose) and starts uvicorn; `WEB_CONCURRENCY` sets the number of workers (Compose passes it from `.env`, 1 by default), and `/metrics` adds up their figures ([API docs](api.md#metrics)).
  With more than one worker, a single worker whose event loop blocks goes unnoticed: the others still answer `/health`, so the healthcheck passes while the requests that worker accepted hang, and uvicorn's supervisor replaces a worker only when it stops answering its ping, which runs in a thread of its own.
  The API therefore runs one worker ([EDN-93](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)), and the load test on the VM kept it there: on the VM's one vCPU a second worker added no throughput, a slower tail and twice the memory ([EDN-88](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md), [results](load-testing.md#run-it-on-the-vm)).
- **Compose** publishes the proxy's port to the network and Grafana's on the host's `127.0.0.1` only (`GRAFANA_PORT`, 3000 by default); no other container publishes one (`tests/integration/test_deployed_container.py` checks it).
  Every container runs with a read-only root file system, without any Linux capability and with `no-new-privileges` (NFR-09), so they write only to their tmpfs mounts and volumes.
  None needed a capability back; the one exception is cAdvisor's user, root, because it reads the Docker socket, which is root-equivalent on the host ([Monitoring](monitoring.md#hardening-and-cadvisors-exception)).
  The API needed one writable path more than its metric files: a tmpfs on `/tmp`, where SQLite writes a sort too large for its cache and Python's `tempfile` writes; without it a large query of the prediction log fails with "disk I/O error".
  nginx's unprivileged image writes only its pid file and buffered bodies, all under `/tmp`, which is a tmpfs too.
  Each container has a memory limit without swap and a process limit (NFR-04): 768 MiB and 256 processes for the API, 64 MiB and 64 for nginx, at least 1.2 times the peak of the laptop's load tests with two workers; `deploy/compose.yaml` gives the measurements.
  The monitoring's limits are 384 MiB for Prometheus, 192 MiB for cAdvisor and 64 MiB for node-exporter, at least three times what each used after the integration suite on a laptop (measurements below); Prometheus grows with the series it holds, and 384 MiB is about twice its estimated peak on the VM.
  Grafana has 512 MiB and 128 processes, for the 171 MiB it held after starting, its 369 MiB peak with the page cache and its 30 processes (laptop, 2026-11-04), with the bundled data sources it does not use turned off, and Alertmanager 64 MiB for its 25 MiB.
  The VM's [load test](load-testing.md#run-it-on-the-vm) of 2026-10-31 measured at most 295 MiB with one worker and 609 MiB with two.
  On the VM, Docker does not enforce the no-swap part: the kernel runs cgroup v1 without `swapaccount=1`, and Docker warns "No swap limit support" and ignores `memswap_limit`.
  That has no effect today, because the VM has no swap; it would matter if swap were added.
  In a container that exceeds its memory limit, the kernel kills the largest process: usually a worker, which uvicorn's supervisor or nginx's master replaces, and when it is the main process, Docker restarts the container as after a crash.
  The proxy starts once the API's healthcheck passes, and the API and the proxy restart on their own after a crash and after a reboot of the VM (`restart: unless-stopped`, NFR-05).
  The API writes its prediction log and the feedback to the named volume `prediction-log`, mounted at `/var/lib/recommenditos`, so they survive a new image; M6's drift job mounts the same volume ([EDN-86](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md), [API docs](api.md#the-prediction-log-and-the-feedback)).
  A hung API, one whose process lives on but stops answering, is restarted too, although Docker's restart policy acts only when the process exits ([EDN-93](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
  Once the API has answered a probe since it started, or at the latest once the healthcheck's 60 s start period is over, a probe that gets no answer from `/health` in two attempts of 6 s kills the server.
  The first answer leaves a marker on the API's `/tmp` tmpfs with the start time of PID 1, so a marker from before a restart counts for nothing.
  Docker's init, which `init: true` puts in front of the server as PID 1, then exits, and `restart: unless-stopped` starts the container again.
  The init is needed because the kernel ignores a kill sent from inside the container to its PID 1, and uvicorn's own signal handlers only ask the blocked event loop to stop.
  The probe kills only the children of Docker's init, and nothing when PID 1 is another process: a container of the image that shares the host's PID namespace inherits the healthcheck too.
  The 6 s also bound overload: `/health` waits once for a thread of a worker's threadpool, behind the valuations (its dependencies are async), so an API that is busy but not hung is killed only when about 128 requests, at about 47 ms each, wait ahead of the probe in one worker, more than the load test's 80 users can send at once ([Load testing](load-testing.md)).
  An overload beyond that, which the load test does not reach, would be taken for a hang and restart the API.
- **nginx** refuses `/feedback` and `/metrics`, versioned or not, with a 403 (FR-10, EDN-13).
  The replay job and Prometheus reach those endpoints at `api:8000` inside the Compose network, never through the proxy.
  nginx matches the normalised path, so `//feedback`, `/v1/./feedback` and percent-encoded spellings are refused too.
  It sends `X-Content-Type-Options: nosniff` and `X-Frame-Options: DENY`, hides its version (`server_tokens off`), and sends no HSTS header, because there is no TLS (NFR-09).
  It refuses bodies above 16 KB, as defence in depth behind the API's own 10 KB limit, and answers its own errors (403, 413, 503) as RFC 9457 problems like the API does (FR-16).
  While the API is down, for example in the seconds after a crash, it answers 503 within 2 s: the problem for every client, and for a browser (an `Accept` header that names `text/html`) a small page that says the price service is restarting and retries by itself every 5 seconds, with `Retry-After: 5` ([web page](web-ui.md#errors)).
  The page is inline in `nginx.conf`, which travels with a release in the stack image, so it reaches the VM with the next deploy and needs no bootstrap run.
  Its access log carries the request ID of each answer: the API's `X-Request-ID`, or nginx's own for a 403, 413 or 503 it answers itself, which it also sends as `X-Request-ID`.
  It resolves the API's address again every 10 s, so a recreated API container is found without restarting nginx.
  nginx runs as a non-root user too (`nginx/nginx-unprivileged`), which is why it listens on 8080 inside its container.
- **Docker** writes every container's log to the host's journal (the `journald` log driver), where it outlives the container, so a deploy that recreates a container keeps its log; journald's own limit, 2 GB of the VM's 20 GB by default, bounds it (NFR-04), and [Logs](monitoring.md#logs) says how to read it ([EDN-104](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
  A local stack (`make stack`) sets `LOG_DRIVER=local`, Docker's `local` driver, at most five compressed files of 20 MB per container, since Docker Desktop's VM has no journald.

## Run it locally

You need Docker with the compose plugin and the pulled model, comparables index, and monitoring samples:

```bash
uv run dvc pull models/lgbm-basic data/processed/comparables.parquet data/monitoring
RECOMMENDITOS_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))') make stack
                    # builds the API and monitoring images, starts the eight services, waits for them (healthy where checked)
make test-integration   # the integration suite against http://localhost:8080
make stack-down
```

`make stack` is `docker compose -f deploy/compose.yaml up -d --build --wait` with three variables: a random Grafana admin password for the run and a Discord webhook that goes nowhere, so that a laptop's alerts never reach the team's channel ([Alerts](monitoring.md#alerts)), both of which `compose.yaml` requires and has no default for; and `LOG_DRIVER=local`, Docker's `local` log driver, instead of the `journald` default of `compose.yaml`, because Docker Desktop's VM has no journald.
`make test-integration` sets `LOG_DRIVER=local` too, unless the shell sets one, because the rollback drill starts its own stacks; CI sets `journald`, so that the drill's journal test runs there.
On Windows without `make`, set all three first, in PowerShell `$env:GRAFANA_ADMIN_PASSWORD = "<any>"; $env:DISCORD_WEBHOOK_URL = "http://127.0.0.1:9/discarded"; $env:LOG_DRIVER = "local"`, and run the same command; any other `docker compose` command of the stack needs them too.
Grafana is then on <http://localhost:3000>, read-only without logging in ([Grafana](monitoring.md#grafana)).
The `Dockerfile` installs third-party wheels from uv's build cache, but builds the `recommenditos` wheel from the build context every time (`--reinstall-package`): the cache is shared by every build on the machine, and uv would otherwise install a wheel it built from another worktree or branch ([#180](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/180)); the integration suite checks that the image holds the checkout's package.
Docker copies a symbolic link into the image as a link, so `models/lgbm-basic`, `data/processed/comparables.parquet`, and `data/monitoring` have to be the files themselves: `find models data/processed/comparables.parquet data/monitoring -type l` must print nothing.
That holds for DVC's default cache type, `copy`, and for `hardlink`; with `symlink`, set `cache.type` to one of those and run `uv run dvc checkout --relink models/lgbm-basic data/processed/comparables.parquet data/monitoring`.

Measured on 2026-10-20 on a 4-core laptop (i5-10210U, 15 GB RAM) with Docker 29.9:

| What | Measured | Target |
|------|----------|--------|
| Image size (`docker image inspect`, uncompressed) | 704 MB (704,252,357 B), measured on 2026-10-23 with the three interval boosters of [#158](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/158) | at most 1 GB (NFR-04) |
| Image size in CD (`docker image inspect`, step "Check the image size"), measured on a GitHub Actions runner on 2026-11-17 with the model of the retrain of 2026-11-14 | 723 MB ([run 44116799200](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/44116799200)), the same in the CD run of 2026-11-14 ([run 43626122457](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/43626122457)) | at most 1 GB (NFR-04), which that step enforces |
| API container memory, idle after the smoke check (`docker stats`), measured on 2026-10-22 | 248 MiB with one worker; 539 MiB with two, a 52 MiB supervisor and two workers (nginx: 7 MiB) | below 1 GB under load (NFR-04, [load test](load-testing.md)) |
| `docker compose up -d` to the first 200 from `/health` through nginx | 5.2 s, image already built | - |
| SIGKILL of the API process to the next 200 from `/health` through nginx, 3 runs | 3.1 to 3.4 s | within 30 s (NFR-05) |
| Memory of the monitoring after the full integration suite (`docker stats`), measured on 2026-11-04 | Prometheus 47 MiB of its 384 MiB, cAdvisor 16 MiB of 192 MiB, node-exporter 17 MiB of 64 MiB: 79 MiB together; the API 167 MiB and nginx 15 MiB, with CI's synthetic bundle | the whole stack within the VM's 3.8 GiB with headroom (NFR-04) |
| `docker compose up -d --wait` of the five services, images present, measured on 2026-11-04 | 4.0 and 4.3 s in two runs | - |
| SIGSTOP of the API's processes (a hang) to the next 200 from `/health` through nginx, measured on 2026-10-23 with the hardening of #200 | 19.4 to 20.8 s in 4 runs, the hang placed right after the API turned healthy, the latest point for a probe to catch it; at most about 21 s (5 s interval, two attempts of 6 s, about 4 s to restart) | within 30 s (NFR-05) |

Measured on the VM on 2026-10-30 (1 vCPU, 3.8 GiB, Docker 28.1.1), with the stack and the runner up:

| What | Measured | Target |
|------|----------|--------|
| Image size (`docker image inspect`) | API 704 MB, nginx-unprivileged 60 MB (`1.30-alpine`, before the slim variant) | at most 1 GB (NFR-04) |
| Streaming the API image from a laptop (`docker save \| gzip \| ssh docker load`, the first deploy) | 103 s | - |
| API container memory, idle after the smoke check (`docker stats`) | 252 MiB of its 768 MiB limit, 8 processes; nginx 3 MiB of 64 MiB | below 1 GB under load (NFR-04) |
| `dockerd` and `containerd` | 116 MiB | - |
| The idle runner (`ps`, resident set) | about 135 MiB: Runner.Listener 87, RunnerService.js 44, runsvc.sh 3 | - |
| `free -h` | about 474 MiB used, 3.1 GiB available, no swap | - |
| `df -h /` | 3.8 GB used, 16 GB free | at least 4 GB free (NFR-04) |
| `deploy.sh deploy` in the pipeline ([run 41132206289](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/41132206289), commit a09f496) | 7 s from start to "runs"; the smoke check from the public internet passed 17 tests | - |
| `deploy.sh deploy` of an image that does not start (tag `deadbeef...`, by hand) | exit 1 after 8.2 s, about 7 s of 503; `.deploy-previous` unchanged | - |
| Reboot (`sudo reboot`) to the first 200 from `/health` through nginx, polled every 0.3 s over SSH | 19.8 s after `uptime -s`; about 26 s from the `reboot` command | within 30 s of the VM being up (NFR-05) |
| SIGSTOP of the API's server process (a hang) to the next 200 from `/health` through nginx, polled every 0.3 s on the VM, while the stack served normally, 2026-10-31 | 19.0 s; a second run restarted the container 15 s after the SIGSTOP (its first 200 was not recorded); each run adds one to the restart count | within 30 s (NFR-05) |
| [Load test](load-testing.md#run-it-on-the-vm) on 2026-10-31, 20 requests/s for 5 minutes, Locust on the VM, image 902de35 | One worker: `/v1/predict` p95 210 ms, no errors, API at most 295 MiB and 61 % of the vCPU on average. Two workers: p95 240 ms, at most 609 MiB; restart count unchanged in both | NFR-02, NFR-03, NFR-04 |
| [Load test](load-testing.md#run-it-on-the-vm) on 2026-12-02, 20 requests/s for 5 minutes, Locust on the VM, the full stack up, one worker, release ed44ebc | `/v1/predict` p95 180 ms, `/v1/price-range` 160 ms, `/v1/comparables` 20 ms; no errors in 6,091 requests at 20.30 requests/s; API at most 306 MiB and 59 % of the vCPU on average; restart count 0 before and after, no alert | NFR-02, NFR-03, NFR-04 |

The reboot, in detail: systemd took 14.3 s to start (3.1 s kernel, 11.3 s userspace), the containers started at 11.4 s, and nginx answered 503 for about 6 s while uvicorn loaded the model.
The API kept its container IP, so nginx's 10 s re-resolve did not delay it; whether it would when the IP changes after a boot was not measured.
The runner was back online, both containers had restart count 0, and the prediction log was unchanged.

The crash test kills the uvicorn process from the host, as the kernel's OOM killer or a segfault would: `docker run --rm --pid=host alpine kill -9 $(docker top recommenditos-api-1 -eo pid,args | awk '$4 == "recommenditos.api" {print $1}')`.
The process is found with `docker top`, because `docker inspect`'s `State.Pid` is now Docker's init in front of it.
`docker kill` is no crash test, because Docker counts it as a manual stop and `unless-stopped` then leaves the container down.
The integration suite runs the same crash test ([Integration tests](#integration-tests)).
Its hang test stops the server and its workers with SIGSTOP instead, as soon as Docker sees the API healthy: they hold the port, so nginx's connection is accepted and never answered, as with a blocked event loop.

## Integration tests

`tests/integration/` tests the stack as a client reaches it, over HTTP through nginx, and the containers as they run.
It covers what the in-process API tests cannot see:

- through the proxy: `/health` answers 200 and reports the bundle in the image, `GET /`, `/docs` and `/openapi.json` answer, a valid `/v1/predict` returns its documented shape, an invalid request and an unknown route return RFC 9457 problems, the security headers are set and the `Server` header names no version;
- the limits and refusals: a body over the API's 10 KB is refused by the API, one over the proxy's 16 KB by nginx, and `/feedback` and `/metrics`, versioned or not, get the proxy's 403 (FR-10, NFR-09);
- on the Docker host: every container of `deploy/compose.yaml` runs with a read-only root file system, no capability, `no-new-privileges` and limits on memory and processes, and as a non-root user except cAdvisor, whose host mounts are all read-only; no container but the proxy publishes a port, and none shares the host's network, PID or IPC namespace; the image holds no package outside the serving runtime of `uv.lock`, its `recommenditos` package matches the checkout module by module, `/metrics` answers inside the Compose network, `/v1/feedback` with the key stores a price that the prediction log on the volume joins to its answer (skipped when the stack runs without a key), every Prometheus target is up and the resource figures of [Monitoring](monitoring.md#the-questions-it-answers) reach Prometheus with a value, Prometheus keeps its TSDB in a named volume with both retention caps, and after a SIGKILL of the API process, and after the API hangs, `/health` is 200 again within 30 s (NFR-05);
- with the API stopped: a browser gets the proxy's HTML page with `Retry-After`, and every other client the unchanged JSON problem (#273);
- the rollback drill: `deploy.sh` puts the previous tag back when a new one does not start, as a second Compose project beside the stack ([Every deploy](#every-deploy)).

```bash
make test-integration                                # against http://localhost:8080
make test-integration STACK_URL=http://<host>:<port> # against another stack
```

The base URL is `RECOMMENDITOS_STACK_URL`, which the make targets set.
The tests that need the Docker host, the crash test among them, run when that URL is a loopback address and are skipped otherwise.
They find the containers of the Compose project `COMPOSE_PROJECT_NAME` names, `recommenditos` by default, so a second stack on the same machine runs the whole suite with its own project ([Contributing](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/CONTRIBUTING.md#before-opening-a-pr)).
`make smoke` never touches containers: it deselects those tests whatever the URL, so a smoke run on the VM, from a runner on it, or through an SSH tunnel cannot kill the production API or inspect the machine's own containers.
`make test-integration` is the full run, for CI and the local stack.
`/health` is compared with the hashes `dvc.lock` records for the bundle and the index (FR-12), unless `RECOMMENDITOS_EXPECTED_MODEL_VERSION` and `RECOMMENDITOS_EXPECTED_COMPARABLES_VERSION` name other versions.
`make test` leaves the suite out (`-m "not integration"` in `pyproject.toml`).

CI's `Integration (Compose stack)` job runs the suite on every pull request that touches the package, the `Dockerfile`, `deploy/`, the dependencies or the suite.
CI cannot `dvc pull` the real bundle, so the job fits `lgbm-basic` on the synthetic fixture into `models/` (`uv run python -m tests.fixtures.synthetic_bundle lgbm-basic models`, which prints the bundle's version and writes a comparables index of the same fixture to `data/processed/comparables.parquet`), builds the image around both, checks the Prometheus configuration with `make prometheus-check`, starts the stack, runs the suite with their versions as the expected ones, prints `docker stats` of every container, prints the containers' logs if anything failed and always tears the stack down.

## Continuous delivery

The `CD` workflow ([`.github/workflows/cd.yml`](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/.github/workflows/cd.yml)) builds the release of every merge to `main`, the API image, the stack image and the monitoring image, and pushes all three to GHCR under the same tags (NFR-13, [EDN-91](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)):

```text
ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<full commit SHA>
ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:latest
ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/stack:<full commit SHA>
ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/stack:latest
ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/monitoring:<full commit SHA>
ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/monitoring:latest
```

The stack image holds the stack files of the commit: everything in `deploy/` except what never travels with a release, which `deploy/.dockerignore` lists: `.env` and its template, and the scripts a person installs once, `bootstrap.sh`, `install-runner.sh` and `deploy.sh` itself.
A new configuration folder such as `deploy/prometheus/` therefore travels without a change to any list.
It is built `FROM scratch` and has no command: `deploy.sh` on the VM copies its files out and runs nothing of it, so it has no packages for the image scan to check.
It stays out of the API image, which keeps holding only code and the model, and whose layers and scan stay as they are.
The monitoring image (`monitoring/Dockerfile`) holds M6's jobs in their own environment and the samples of the `monitoring_samples` stage they read; the [replay](monitoring.md#replay) runs from it.

It starts when a CI run on a push to `main` finishes, and only if that run passed, so a commit whose CI failed never publishes an image.
It works on the commit CI tested (`github.event.workflow_run.head_sha`), not on the tip of `main`, which a later merge may have moved.
A commit that changes nothing but `docs/`, `reports/` and the Markdown files at the top level builds nothing; the run is green and its summary says so.
A manual run (**Actions**, **CD**, **Run workflow** on `main`) builds the tip of `main` again if CI passed on it, for a run that failed on something outside the commit, such as a registry outage.
A failed step that depends on a GitHub setting, the DagsHub secrets or the permission to push the package, says in the job summary which setting to check.

For every other commit, one job:

1. pulls `models/lgbm-basic`, `data/processed/comparables.parquet` and `data/monitoring/` at the versions `dvc.lock` points to (FR-12, EDN-08);
2. builds the image with the OCI labels `source`, `revision` (the commit), `version` and `created`, reusing unchanged layers from the GitHub Actions cache, the stack image from `deploy/` and the monitoring image with the samples, with the same labels;
3. fails if the image is larger than 1 GB (NFR-04);
4. starts the Compose stack with it and runs the [integration suite](#integration-tests) with no expected-version override, so `/health` has to report the hashes `dvc.lock` records, and then a replay of 20 control and 20 ES listings, every one of which must be priced and its price stored;
5. scans every image of the Compose stack, eight in all (the API image, the monitoring image, nginx, Grafana, cAdvisor, node-exporter, Prometheus, and Alertmanager), with trivy and fails on a HIGH or CRITICAL vulnerability that has a fix available ([Vulnerabilities and dependency updates](#vulnerabilities-and-dependency-updates));
6. pushes `:<commit SHA>` of the stack image and the monitoring image, then of the API image, so an API image on GHCR always has the rest of its release there, and moves `:latest` of all three to it, unless `:latest` already names a newer commit, which happens when the CI runs of two merges finish in the opposite order;
7. writes the pushed tags, the digests, the model and index versions `/health` reported, the image size and the job's runtime into the job summary.

Only the `dvc pull` step sees the DagsHub token.
It pulls through `.github/scripts/dvc-transfer.sh`, which runs `dvc pull` up to three times, 30 s and then 60 s apart, because DagsHub sometimes closes a connection before the last byte of a file (`TransferEncodingError`), which DVC does not retry itself; that failed the CD run of a merge twice on 2026-11-17 ([#375](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/375)).
DVC keeps the files that arrived, so a later attempt only fetches the rest, and each failed attempt leaves a warning in the log.
A pull takes about 10 s, but each failed attempt of 2026-11-17 hung for about 3.5 minutes first, so three failures cost about 12 minutes, within the job's 30; only when the third attempt fails too does the step fail, with DVC's errors above it.
It is a secret of the GitHub Environment `dagshub`, which only `main` may use, and the step writes it into `.dvc/config.local`, as on a laptop, and deletes that file when it ends.
The job's token may read the repository and write packages, nothing more.

The build stages' layers come from the GitHub Actions cache (`type=gha`, `mode=max`), so a commit that leaves the serving runtime unchanged skips the install of the third-party dependencies.
Each Dockerfile first exports the part of its lock the image installs (`uv export --locked --format requirements.txt`, without the project and without the dependency groups the image leaves out, every package pinned to its locked version with the hashes of its files) and installs the environment from that file alone, with `uv pip sync --require-hashes`, which finds the files through the index, PyPI, and refuses any whose hash the lock does not record ([EDN-106](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
BuildKit keys the install step on the file's content and on the layers below it, so three things rebuild the environment layer: a change to the serving runtime's packages (a version, a hash, or a package added or removed in `[project] dependencies` of `pyproject.toml` or among their dependencies, and for the monitoring image any package of `monitoring/uv.lock` outside its `dev` group), a new digest of the Python base image, and a new digest of the uv image, which the stage copies uv from.
Dependabot moves both digests, so their pull requests rebuild the layer too; the export itself was byte for byte the same with uv 0.13.6 and 0.13.7, so a uv bump changes the layer only through the copied binary.
A change to `uv.lock` that touches only dependency groups the image does not install, such as Dependabot's weekly bumps of `types-*` stubs, runs the export again, in about a second, but leaves its output byte for byte the same, so the install step stays `CACHED` and the environment layer keeps its digest ([#346](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/346)).
This matters because a rebuilt environment is never byte-identical to the one before: an uncached install writes new bytecode files and timestamps, so its layer gets a new digest even with the same packages, and the VM pulls it again, 176 MB for the API image and 370 MB for the monitoring image.
Before #346 the install read `uv.lock` itself, so every change to the lock rebuilt the layer: the dev-only bumps #330 and #268 each gave the API image a new environment layer.
This holds only while CD's cache still holds the install step: the GitHub Actions cache keeps at most 10 GB per repository and evicts entries beyond that, and a CD run that finds no cached install rebuilds the environment, gives its layer a new digest, and makes the VM pull it once, whatever the lock change was.
Built locally on 2026-11-11 with uv 0.13.7, a fresh `docker-container` builder per build, and a local cache, as CD builds with its own: with the `types-tqdm` bump of #355 applied to `uv.lock` of 6592fe1, the API image's install step was `CACHED` and its environment layer kept its digest (`541752878532`), and with the `types-pyyaml` bump of #353 applied to `monitoring/uv.lock`, so did the monitoring image's (`0337aea9dfa3`); the runtime bumps of #354, `pydantic` among them, rebuilt the API image's layer (`bf903482c064` before them), while the Dockerfiles before #346 gave both dev-only bumps a new environment layer.
The package lists, the file trees, and every file but the bytecode were the same as with the `uv sync` before.
The runtime stage copies the environment in two layers, with the bundle and the index between them, ordered from the least to the most often changed (`docker history`, measured on 2026-10-23):

1. the third-party dependencies, 535 MB, which only a change to the serving runtime in `uv.lock` or a new base or uv image rebuilds;
2. the model bundle, 45 MB, and the comparables index, 2 MB, which a model promotion changes;
3. the `recommenditos` package, 1.5 MB, laid over the dependencies' environment.

Docker rebuilds every layer above a changed one, so a code change rebuilds only the package's layer and a model promotion, which changes only `dvc.lock`, the three upper layers.
The sizes above are uncompressed; the transfers below are compressed, as the registry stores them.

CD uploads every layer of the image again on each run, about 230 MB in about 19 s (CD run [39938399277](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/39938399277)), because an image loaded into the runner's Docker has no record of which layers the registry already holds.
Those uploads are byte-identical to the layers GHCR already has, so GHCR stores nothing new, and the VM pulls only the layers whose digests changed: about 0.6 MB for a code change and about 17 MB for a model promotion.
A local run with two fresh Docker 28.0.4 daemons, the runner's version, and a shared build cache confirmed this on 2026-10-23: both pushes uploaded all 12 layers, with the same 12 digests.
An upgrade of Docker on the runner may change how it compresses and so every digest once, which costs the VM one full pull.
While the environment was a single layer with the package in it, a code change changed that layer and the two above it, 183 MB compressed for the VM to pull.
The job summary states each run's runtime.
Built locally with the job's steps on 2026-10-22, the image was 704 MB and passed the 27 tests of the integration suite against the hashes `dvc.lock` records.

The one layer a cache can keep out of date is the apt line of each runtime stage, which upgrades `libzstd1` and `zlib1g` from Debian's archive and, in the API image, installs `libgomp1`: a cached layer keeps the versions of the day it was built, while CI builds without a cache and takes Debian's newest, so a security fix published in between would pass CI and fail CD's image scan ([#314](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/314)).
CD therefore first reads the `Date` of the `trixie` and `trixie-security` Release files (`tools/debian_archive_state.py`, under 1 s) and passes both as the build argument `DEBIAN_ARCHIVE_STATE`, which both Dockerfiles declare just above their apt line.
A changed value misses the cache from that line on, so the first CD run after Debian publishes rebuilds the apt layer and the layers after it, and every other run keeps the cache.
Debian publishes into `trixie-security` about daily: it announced 126 security advisories across its releases on 50 of the 61 days of September and October 2026.
The rebuild costs at most about 60 s for the API image and 100 s for the monitoring image, most of it in exporting the rebuilt layers to the runner's Docker and to the cache, measured on CD run [42399145722](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/42399145722), which rebuilt both runtime stages.
The dependencies are not installed again, and every `COPY` below the apt line uses `--link`, which builds its layer on an empty snapshot instead of on the layers below, so that its digest depends on its files alone.
Built locally with two keys on 2026-11-08 (a `docker-container` builder and gzip-compressed OCI output, as a registry stores the layers), the images changed only in the apt layer and the small `RUN` layers after it, 0.3 MB for the API image and 0.7 MB for the monitoring image, which is what the VM pulls after such a rebuild; without `--link`, the environment's layer changed too, 171 MB and 370 MB.
The release that introduced `--link` (94afbdc, #340) changed the environment layers of the API image (171 MB) and the monitoring image (370 MB) once, so the VM pulled them once; later releases keep them unless the serving runtime in the lock, the base image, or the uv image changes.
`--link` left the final file trees the same, with the same paths, owners, permissions, sizes, and link targets.
The step's log names the key it used, and on a run after Debian published, the build shows the apt step as `DONE` instead of `CACHED`.
When a Release file cannot be read, the key is today's date and the job shows a warning, so an outage of Debian's archive costs at most one rebuild a day and never a release.
Rebuilding the runtime stage on every run would add about 160 s to each CD run, whose median is about 8 min, a weekly key would leave CD failing for up to a week after a fix, and a CD without a cache would make the VM pull the whole environment, about 540 MB compressed for both images, on every release, because an uncached build writes new bytecode files and timestamps into it ([EDN-105](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).

The package is private: the organisation does not allow public packages (the visibility dialog says "Setting is disabled by organization administrators", 2026-10-30).
The image holds no secret and no personal data, as the API key is passed at run time, but pulling it takes a token that may read packages.
The VM keeps none: the Deploy workflow's job on the VM hands its own token, which expires with the job, to `deploy.sh` for one pull ([Every deploy](#every-deploy), [EDN-94](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
That token may read the package because CD's token created it, which gives this repository access to it (**Package settings**, **Manage Actions access**).
A team member checks a commit's image with the GitHub CLI's token, which may read packages (`gh auth status` lists `read:packages`):

```bash
gh auth token | docker login ghcr.io -u <github-user> --password-stdin
docker pull ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<SHA>
docker inspect --format '{{json .Config.Labels}}' ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<SHA>
```

## Deploy to the VM

### The VM

Verified on 2026-10-30 by the first bootstrap and deploy ([#134](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/134)):

- FIB Virtech (OpenNebula), template `sense VPN`, internal IP 172.16.4.52.
  Ubuntu 20.04.6 LTS, kernel 5.4.0-66, x86_64, 1 vCPU, 3.8 GiB RAM, no swap, a 20 GB disk (18 GB free before Docker), cgroup v1 and `overlay2`.
  The Ubuntu 24 template could not be created: its minimum disk exceeds the account's storage limit.
  We have sudo as `alumne`.
  There are no backups, and the VM is erased at the end of term.
- Docker Engine 28.1.1 and the compose plugin 2.35.1, the newest packages in Docker's apt repository for `focal`.
- SSH: `nattech.fib.upc.edu` port 22052 reaches the VM's port 22 with UPClink connected, not from the public internet.
  From the university's Wi-Fi (eduroam, UPC address 147.83.201.170) the connection timed out on 2026-11-04, so UPClink is needed on campus too; another UPC network may answer, but none has been checked.
- HTTP: `nattech.fib.upc.edu` ports 40520 to 40529 reach the VM's ports 8080 to 8089, from the public internet.
  The API's public URL is `http://nattech.fib.upc.edu:40520`, so the stack's `HTTP_PORT` is 8080.
- The NAT does not serve the public ports to the VM itself, nor to clients on the UPC network or UPClink: the answer is "Empty reply from server".
  A check from a laptop on UPClink therefore needs an SSH tunnel, `ssh -p 22052 <admin>@nattech.fib.upc.edu -N -L 18080:127.0.0.1:8080`, then `make smoke SMOKE_URL=http://127.0.0.1:18080`, or a poll over SSH on the VM.
  A check from outside needs the public internet; the Deploy workflow's smoke job runs there.
- There is no TLS: the host name is shared, and port 80 is not forwarded.
- The SSH commands on this page need the port: `ssh -p 22052`, `scp -P 22052`.
  A `Host` entry with `HostName nattech.fib.upc.edu` and `Port 22052` in `~/.ssh/config` makes `<vm>` work as written.

### How the image gets there

[Continuous delivery](#continuous-delivery) pushes the release of every merge to GHCR, and the VM pulls it from there: `deploy/deploy.sh` on the VM pulls the commit's API, stack, and monitoring images, logged in with a token it is handed for those pulls, and starts them.
The VM therefore needs Docker, `deploy.sh`, the stack's `.env` and the [runner](#turn-continuous-deployment-on), and none of the repository, uv, DVC, a DagsHub token or a lasting registry credential, which would otherwise sit on a shared university machine.
The stack files reach it with every release ([The stack files on the VM](#the-stack-files-on-the-vm)).
It also keeps the DVC cache and the build cache off the VM's 20 GB disk (NFR-04).
When GHCR cannot be reached, a laptop builds the three images and streams them to the VM with `docker save | ssh docker load` instead ([Every deploy](#every-deploy)).

### First time: bootstrap a fresh VM

From the repository root on your laptop, with `<admin>@<vm>` the account the lecturer gave us (`alumne`, with sudo) and the SSH port of [The VM](#the-vm):

```bash
ssh-copy-id -p 22052 <admin>@<vm>                          # once, if you log in with a password
scp -P 22052 -r deploy <admin>@<vm>:
ssh -t -p 22052 <admin>@<vm> sudo bash deploy/bootstrap.sh
```

Run the same two commands to bring a changed `bootstrap.sh` or `deploy.sh` to the VM: `scp -r deploy <vm>:` replaces the files of `~/deploy`, whereas a named target directory that already exists, such as `<vm>:some-dir`, would receive a nested `some-dir/deploy/` and leave the old files in place.
The stack files need neither: they come with every release.

`bootstrap.sh` is idempotent and does four things:

1. installs Docker Engine and the compose plugin from Docker's apt repository, following Docker's install page (it first removes the distribution's conflicting packages, such as `docker.io`), and enables Docker at boot;
2. creates the deploy user `recommenditos`, a member of the `docker` group, whose home `/opt/recommenditos` holds the stack, and of `systemd-journal`, to read the containers' logs, and creates `/var/log/journal` where it is missing, so the journal outlives a reboot ([Logs](monitoring.md#logs));
3. lets every SSH key of the account that ran it log in as `recommenditos`, so that every later step is `ssh recommenditos@<vm>` without sudo;
4. installs `deploy.sh` and `.env.template` into `/opt/recommenditos`, and creates `.env` from the template, readable by the deploy user alone, unless it exists; the stack files come with the first deploy.

The `.env` starts from the template with `HTTP_PORT=8080`, the VM port that the public port 40520 reaches ([The VM](#the-vm)); check it:

```bash
ssh -p 22052 recommenditos@<vm> 'grep HTTP_PORT .env'
```

The `docker` group is root-equivalent on that machine; only the deploy user and the admins belong in it.
Set FR-10's API key in the same `.env` (`RECOMMENDITOS_API_KEY`, generated on the VM as the template says); it never enters the repository (NFR-15).

### Every deploy

The `Deploy` workflow ([`.github/workflows/deploy.yml`](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/.github/workflows/deploy.yml)) deploys every image that [continuous delivery](#continuous-delivery) pushes; it has been [on](#turn-continuous-deployment-on) since 2026-10-30 (NFR-13).
It starts when a CD run on `main` finishes, and only if that run passed and pushed an image: a commit that changes only `docs/`, `reports/` or top-level Markdown files builds none and deploys nothing.
It deploys the image's commit SHA tag, never `:latest`, in five jobs.
The two that act on the VM run on the self-hosted runner there, which may run nothing but `deploy.sh` ([Turn continuous deployment on](#turn-continuous-deployment-on)); the other three run on GitHub-hosted runners:

1. **Prepare** names the commit from the CD run's title (`CD of <SHA>`), and checks that `SMOKE_URL` is set and that CD pushed an image for the commit.
2. **Deploy on the VM**, the job of the GitHub Environment `production`, reads the tag the VM runs, and skips the commit if the VM already runs a newer one that contains it, which happens when the CD runs of two merges finish in the opposite order (the rule that keeps `:latest` moving forward); GitHub's compare API answers that, since the runner has no clone.
   It then runs `deploy.sh deploy <SHA> --registry-token-stdin`, which logs in to GHCR with the job's token, pulls the stack image, then the API image and every other image the new `compose.yaml` names in the release's GHCR namespace with its tag, behind a profile or not, such as the monitoring image, deletes the login, puts the stack files beside `.env`, sets `API_IMAGE_TAG` in `.env`, runs `docker compose up -d --wait --remove-orphans`, and asks the proxy for `/health`; if the stack does not come up healthy, `deploy.sh` starts the previous tag with its stack files again and the run fails.
3. **Smoke check** checks out the deployed commit and runs `make smoke` against `SMOKE_URL`, the VM's public address, from outside the VM, the outside view the proxy rules are about.
   It starts once the deploy job has ended, so the new tag serves for as long as this job takes to start and install the environment before it is checked.
4. **Put the previous tag back** runs on the VM only when the smoke check failed: `deploy.sh rollback` starts the previous tag with its stack files again and the run fails.
5. **Write the summary** writes the deployed commit, the outcome and the tag that runs now into the run's summary.

Deploys never overlap and are never cancelled: the workflow's runs queue in the order they arrive (`concurrency` with `queue: max`), and `deploy.sh` holds a lock on the VM, so a deploy by hand waits for a running one.
The smoke job checks out the deployed commit, so the smoke suite holds `/health` to that commit's `dvc.lock` (FR-12).

A manual run (**Actions**, **Deploy**, **Run workflow** on `main`) deploys the full commit SHA it is given, an older one too: that is how an earlier version is redeployed on purpose, for example after a promoted model regressed (FR-15).
Any tag CD pushed can be deployed this way, since GHCR keeps them all.

`deploy.sh` is also how a deploy runs by hand, over SSH with UPClink connected, or on the VM as `recommenditos`.
The package is private, so a pull needs a token on standard input, here the GitHub CLI's; `deploy.sh` keeps it for the one pull and writes it nowhere:

```bash
gh auth token | ssh recommenditos@<vm> ./deploy.sh deploy <full commit SHA> --registry-token-stdin
make smoke SMOKE_URL=http://<vm-host>:<port>
```

`--wait` returns once every service is running, and healthy where it has a healthcheck, and `make smoke` is what says the deployment worked: it runs the [integration suite](#integration-tests) against the VM, without the tests that need the Docker host, and exits non-zero on any failure.
Run it from outside the VM, because the proxy rules it checks are about requests from outside.

The rollback is rehearsed against the local stack by `tests/integration/test_deploy_rollback.py`, part of `make test-integration` and CI's integration job.
It sets up the VM's stack directory (`.env` and `deploy.sh`) in a temporary directory and runs it as a second Compose project on a port of its own, with releases of its own: the API image under test, and stack images built from the checkout's `deploy/`, some with a changed `nginx.conf` or an extra service.
It deploys a good release, then one whose server exits as soon as it starts, and checks that the first tag and its stack files are back, run and answer through the proxy; another test checks `deploy.sh rollback`, the step that follows a failed smoke check, and that it brings back the previous stack files too.
Further tests check that a changed `nginx.conf` reaches the proxy and leaves `.env` as it was, that rolling back to a release without a service removes that service's container and keeps every named volume and the prediction log in it, that the first deploy takes over stack files that were copied by hand, that the stack image holds exactly the files that travel, that a deploy removes the release of two deploys back and keeps the rest, and that a rollback finishes when `deploy.sh`'s output is closed, as a cancelled run or a closed terminal would.
`tests/test_deploy_script.py` covers what needs no Docker, with a stand-in for it: a tag without a stack image, a stack image that cannot be pulled, and one that holds a `.env`.
The drill's tags are full commit SHAs, the only tags `deploy.sh` accepts.
On a laptop on 2026-10-22, `deploy.sh deploy` of the broken tag returned 7 s after it started, with the previous tag serving again; on the VM on 2026-10-30 the same drill by hand took 8.2 s ([measurements](#the-stack)).
CI's integration job runs beside the `Tests` job, which took 5 minutes on the pull request that added the drill, so the drill does not lengthen a CI run.

**Fallback without GHCR.** CD builds three images of a release, and so does the laptop: the API image, the stack image, and the monitoring image of [the replay and the drift job](monitoring.md#replay).
From the repository root, at the commit to deploy, after `uv run dvc pull models/lgbm-basic data/processed/comparables.parquet data/monitoring` (the monitoring image bakes `data/monitoring/` in, and its build fails without it), the release is built locally, given the names the VM's `.env` expects and streamed to the VM:

```bash
TAG=$(git rev-parse HEAD)
NAMESPACE=ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos
IMAGE=$NAMESPACE/api
STACK=$NAMESPACE/stack
MONITORING=$NAMESPACE/monitoring
docker build --no-cache -t $IMAGE:$TAG .
docker build -f deploy/stack.Dockerfile -t $STACK:$TAG deploy
docker build --no-cache -f monitoring/Dockerfile -t $MONITORING:$TAG .
docker save $IMAGE:$TAG $STACK:$TAG $MONITORING:$TAG | gzip | ssh recommenditos@<vm> docker load
ssh recommenditos@<vm> ./deploy.sh deploy $TAG
make smoke SMOKE_URL=http://<vm-host>:<port>
```

The commands are CD's build steps without its labels, which `deploy.sh` does not read, and without its cache.
The laptop's own BuildKit cache can hold an apt layer from the day of an earlier build, with the versions of that day ([the apt layer](#vulnerabilities-and-dependency-updates)), so both builds that have an apt line run with `--no-cache`, which `make image` does not pass.
Instead of `--no-cache`, pass `--build-arg DEBIAN_ARCHIVE_STATE="$(uv run python tools/debian_archive_state.py)"` to both builds, as CD does, to rebuild only from the apt line on.
No scan runs on these images: CD scans before it pushes, and this path skips CD.
`deploy.sh` looks for every image of the release in its namespace, the three of them, and pulls each one the VM lacks, with the registry token when it is given one.
With all three loaded it pulls none of them.
When the stack image is missing and GHCR cannot be reached, it prints "pulling <image> failed: <the last line of Docker's error>" and "the stack files of <tag> are not available; nothing changed"; when the API or the monitoring image is missing, it prints "pulling <image> failed; nothing changed".
A laptop that sends only two images therefore fails at the third.
The other images of the stack (nginx, Prometheus, cAdvisor, node-exporter, Alertmanager, Grafana) are not in that namespace, and `docker compose up` pulls each one the VM lacks from its own registry.
cAdvisor comes from `ghcr.io/google`, so GHCR being down stops it too: the fallback works only when the VM already holds the digest that `compose.yaml` pins for it, as after an earlier release with the same pin.
A release that moves a pin needs the registry; the deploy then stops at `up` and puts the previous release back.
On Windows, run these in Git Bash or WSL: Windows PowerShell 5 corrupts binary data in a pipe.
Without either, save to a file instead: `docker save -o release.tar $IMAGE:$TAG $STACK:$TAG $MONITORING:$TAG`, `scp release.tar recommenditos@<vm>:`, `ssh recommenditos@<vm> 'docker load -i release.tar && rm release.tar'`; the archive holds all three images, so it must not stay on the VM's 20 GB disk.

### A release that needs a new variable in `.env`

`.env` stays on the VM and never travels with a release, so a release whose `compose.yaml` requires a variable that `.env` lacks cannot start there.
`deploy.sh` checks the new `compose.yaml` with `.env` before it changes anything (`docker compose config`), so such a deploy fails with "Compose does not accept the compose.yaml of ...", and the release that runs keeps running.
Below that line it shows Compose's own error, which names the variable, as in `required variable GRAFANA_ADMIN_PASSWORD is missing a value`, or the line of `.env` that Compose cannot read.
The Deploy workflow's log is public, and such an error can quote a line of `.env`, so `deploy.sh` replaces every value of `.env` of 8 characters or more in it by the variable's name in angle brackets, also where Compose quotes the value with escapes, as in `unterminated quoted value <RECOMMENDITOS_API_KEY>`, and leaves out Compose's warnings, since one names a `$NAME` found inside a value; `tests/test_deploy_script.py` checks this against the real Compose.
`compose.yaml` requires a variable with `${NAME:?...}` when a stack without it would be broken without anyone noticing, as for `GRAFANA_ADMIN_PASSWORD` and `DISCORD_WEBHOOK_URL` ([Monitoring](monitoring.md#grafana)); an empty value counts as missing.
Before such a pull request is merged, add the variable to `/opt/recommenditos/.env`, readable by the deploy user alone, with the value from the team's own `.env`:

```bash
ssh -p 22052 recommenditos@<vm>
umask 077; nano /opt/recommenditos/.env     # add the line NAME=value, as in deploy/.env.template
grep -c '^NAME=.' /opt/recommenditos/.env   # 1
```

A variable the running release does not use yet changes nothing for it, so this step can come any time before the merge.
The pull request says so in its body, and `deploy/.env.template` documents every variable.

### The stack files on the VM

A release carries its stack files, so a merge that changes only `compose.yaml`, `nginx.conf` or a configuration folder in `deploy/` deploys like any other, and a rollback brings back the files that ran with the previous tag ([EDN-94](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md), [#279](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/279)).
In `/opt/recommenditos`:

| Path | What it is |
|------|------------|
| `.env` | The stack's settings and secrets; never part of a release, and `deploy.sh` changes only `API_IMAGE_TAG` in it |
| `deploy.sh`, `.env.template` | Installed by `bootstrap.sh`; never part of a release |
| `stacks/<hash>/` | One set of stack files, copied out of a stack image and named by the hash of its contents |
| `stack` | The link to the set that runs; `deploy.sh` runs Compose with the directory it names, `stacks/<hash>/compose.yaml`, and `--env-file .env` |
| `.deploy-previous`, `.deploy-previous-stack` | The tag and the set that ran before the last deploy, for `rollback` |

`deploy.sh` copies a stack image's files into a new directory under `stacks/` and points `stack` at it in one rename, after it has checked that `compose.yaml` is there and that Compose accepts it; it refuses a stack image that holds a `.env`, a link or anything else but files and directories.
A release whose stack files equal the running ones keeps their directory, so its deploy leaves every container with a bind mount as it is.
A change to any stack file gives the whole set a new directory, so Compose recreates every container that bind-mounts one of its files, today the proxy, Prometheus, Alertmanager, and Grafana, while a container without one, such as the API, is recreated only when its own configuration or image changes.

A merge that touches `deploy/` therefore changes the production host's Docker setup, its ports, mounts, privileges and volume names, with no person involved.
`compose config` checks only that Compose accepts the file; what decides whether a release stays are the health check of `deploy.sh` and the public smoke check, after which a failure rolls the tag and the stack files back together.
Review a change to `deploy/` as a change to the VM.
After a successful deploy, `deploy.sh` keeps the running set and the previous one and removes the others.

`deploy.sh` does not go back on a really full disk (tested on a full 256 KB tmpfs; that ext4 acts the same is inferred).
There `set_tag`'s `sed -i` cannot write its temporary file and exits 4, so a failed deploy prints no `running:` line, and `.env` and `stack` keep the failed release instead of going back.
A `rollback` on a full disk exits 4 before it changes anything.
A good deploy that cannot write `.deploy-previous` leaves it empty and exits 1, so the new release runs with no rollback target.
The guard is the [DiskFreeLow](monitoring.md#diskfreelow) alert, which fires below NFR-04's 4 GB, long before the disk is full; the deploy has no disk check of its own.

To start the stack again by hand, for example after a change to `.env`, run `./deploy.sh deploy <the tag that runs>`.
A Compose command by hand has to name the directory behind the link, as `deploy.sh` does, `docker compose -f "$(readlink -f stack)/compose.yaml" --env-file .env up -d --wait` from `/opt/recommenditos`: with `-f stack/compose.yaml`, the bind mounts get paths through the link, which differ from `deploy.sh`'s, so Compose recreates the same four containers as for a changed stack file, and the next deploy recreates them again (`docker compose config --hash '*'` shows the difference).

`docker compose up` runs with `--remove-orphans`, so the stack always matches its release: a service that the new `compose.yaml` no longer has, after a rollback for example, loses its container.
A service behind a profile, such as the [replay](monitoring.md#replay), is part of the release without being started by `up`, and a replay that runs while a deploy happens keeps running; CI's integration job checks that with the runners' Compose (v2.38.2 on 2026-11-04), and it holds for the VM's 2.35.1 too: the check that decides what is an orphan (`isOrphaned`) is the same in both versions, and 2.35.1's compose-go (v2.6.0) reads `--profile '*'`.
`up` pulls without a login, and the GHCR packages are private, so `deploy.sh` pulls every image of the release itself, with the registry token, and `.env` names the monitoring image's repository in `MONITORING_IMAGE`.
Its named volumes stay, as do all others, since Compose removes a volume only when asked to with `down -v`; the prediction log survives every deploy and rollback.

Two cases keep the stack files that run now, and `deploy.sh` says so in its log:

- a tag CD pushed before stack images existed (before #279) has none, and GHCR answers `manifest unknown` (Docker's classic image store, the VM's, prints it so; checked on 2026-11-04); any other failure to pull the stack image stops the deploy with nothing changed;
- `rollback` to a previous tag that the older `deploy.sh` recorded, without its stack files.

Before #279, the stack files were copied by hand beside `.env`; the first deploy of the new `deploy.sh` takes them over as `stacks/<hash>/`, as the previous release, and removes the copies once a release runs without them.

`deploy.sh` itself never travels with a release, since it must not replace itself; a change to it reaches the VM through the [bootstrap](#first-time-bootstrap-a-fresh-vm), or by installing the one file as `alumne`, beside the old one and renamed over it, so that a running deploy is not disturbed:

```bash
scp -P 22052 deploy/deploy.sh <admin>@<vm>:
ssh -t -p 22052 <admin>@<vm> 'sudo install -m 755 -o recommenditos -g recommenditos deploy.sh /opt/recommenditos/.deploy.sh.new && sudo mv -f /opt/recommenditos/.deploy.sh.new /opt/recommenditos/deploy.sh && rm deploy.sh'
```

The sudoers rule names the path `/opt/recommenditos/deploy.sh` and its three commands, which stay the same, so it needs no change.

To check that the VM runs the stack files of `main`, compare them with the stack image of the commit it runs, or with the repository:

```bash
ssh -p 22052 recommenditos@<vm> ./deploy.sh status        # the tag, its health and the stack files
ssh -p 22052 recommenditos@<vm> cat stack/compose.yaml | diff - deploy/compose.yaml
ssh -p 22052 recommenditos@<vm> cat stack/nginx.conf | diff - deploy/nginx.conf
```

### Roll back, inspect, clean up

On the VM, as `recommenditos`:

```bash
./deploy.sh status                           # the tag that runs, its health and the previous tag
./deploy.sh rollback                         # start the previous tag again
./deploy.sh deploy <full commit SHA>         # start a tag whose image is on the VM; to pull one, see Every deploy
cat deploy-history.log                       # every deploy and rollback, with its time and outcome
cat deploy-last-run.log                      # the whole output of the last deploy or rollback
docker compose -p recommenditos ps           # state and health of the containers
docker compose -p recommenditos logs -f --tail 100   # the logs, joined by request_id (api.md#following-one-request)
cat stack/compose.yaml                       # the stack files that run (The stack files on the VM)
docker stats --no-stream                     # memory and CPU of every container against its limit
docker compose -f "$(readlink -f stack)/compose.yaml" --env-file .env exec prometheus \
  wget -qO- 'http://127.0.0.1:9090/api/v1/targets?state=active'   # is every target up?
```

Prometheus publishes no port; [Monitoring](monitoring.md#reachable-only-inside-the-stack) has more queries and a temporary SSH tunnel to its web page.

After a change to `.env`, `./deploy.sh deploy <the tag that runs>` starts the stack again with it, with the stack files that run.
`rollback` goes back one step, to the tag and the stack files that ran before the last deploy; to go further back, deploy an older tag.
After a successful deploy, `deploy.sh` removes the images of the tags it deployed before (the API, stack, and monitoring image of each), except the one that runs and the previous one, since each costs disk, of which there is 20 GB; any other tag can be pulled again.
It leaves every other image alone: nginx, Prometheus, Alertmanager, cAdvisor, node-exporter, and Grafana, each pinned by digest in `compose.yaml` (`tag@sha256:...`), and any image that was pulled or loaded but never deployed.
So after an update of one of them, its old version stays on the disk until it is removed by hand.

Never run `docker image prune -a` on the VM.
It removes every image that no container uses, the API, stack, and monitoring image of the previous tag among them.
`rollback` needs the API and the monitoring image (its stack files are in `stacks/`): it starts the previous release with `compose up --no-build` and has no registry login, and the GHCR packages are private (`deploy.sh`'s header).
After such a prune, do not run `rollback`; deploy the previous tag with a registry token instead, which pulls its images ([Every deploy](#every-deploy)).
`-a` also removes the running release's stack image, which no container uses, so `./deploy.sh deploy <the tag that runs>` after a change to `.env` fails without a registry token and changes nothing.

#### Remove old third-party images

`docker image prune` without `-a` removes every dangling image that no container uses, and cannot spare one.
On the VM (Docker 28.1.1, the classic image store) these include the images pulled as `tag@sha256:...`: Docker stores them under the digest only ([`favorDigest`](https://github.com/moby/moby/blob/v28.1.1/reference/store.go#L107-L123)), and the prune takes every image without a tag ([`ImagesPrune`](https://github.com/moby/moby/blob/v28.1.1/daemon/images/image_prune.go#L99-L113)).
The containerd image store does not count them as dangling ([`isDanglingImage`](https://github.com/moby/moby/blob/v28.1.1/daemon/containerd/soft_delete.go#L72-L75)), so there this prune leaves them.

An image that the last deploy replaced belongs to the rollback, although no container uses it.
On the VM, as `recommenditos`, this check prints the third-party images that only the previous release names:

```bash
comm -23 <(grep -o 'image: .*@sha256:.*' "stacks/$(cat .deploy-previous-stack)/compose.yaml" | sort) \
         <(grep -o 'image: .*@sha256:.*' stack/compose.yaml | sort)
```

1. Wait until no deploy is running.
   Then the last line of `deploy-history.log` must say `ok`, and `docker compose -p recommenditos ps` must list every service of `stack/compose.yaml` except `replay`.
   If not, do not prune; go to step 4.
2. Run the check.
   Skip it if `.deploy-previous-stack` does not exist, as after a `rollback`: then no other stack files are left to go back to.
3. If the check printed nothing, not even an error, or was skipped, run `docker image prune` (never with `-a`), and stop here.
4. Otherwise, do not prune.
   Compare `docker image ls --digests` with both `compose.yaml` files, and remove only third-party images whose digest is in neither, one at a time: `docker image rm <repo>@<digest>`, never with `-f`.
   Docker does not delete an image that a container uses.

If a third-party image of the previous release is missing anyway, `rollback` makes Compose pull it, which needs the network (inferred from `start` in `deploy.sh`, which does not check the images, and from Compose 2.35.1's source).
If that pull fails:

- `rollback` exits with 2, and `.env` and `stack` already point to the previous release.
- Inferred from Compose's source: it stops before it changes a container ([`create`](https://github.com/docker/compose/blob/v2.35.1/pkg/compose/create.go#L83-L119)), so the release that you wanted to replace keeps running.
  `./deploy.sh status` names its image in the line `the api container runs ...`; the line `running:` shows the tag in `.env`.
- Run `./deploy.sh rollback` again when the registry answers; it keeps the record of the previous release until it succeeds.

### Turn continuous deployment on

Continuous deployment has been on since 2026-10-30: the repository variable `DEPLOY_TO_VM` is `true`, and the steps below are what turning it on took, to repeat on a new VM ([EDN-94](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
The `Deploy` workflow runs its jobs on the VM only while the variable is `true`; while it is not, each run is green and its summary says that deploying is off.
GitHub's documentation says that running a workflow that references a missing environment creates it, without any protection; whether a skipped job does that too is not documented, so `production` may already exist, empty, after the first run.
While `DEPLOY_TO_VM` is `true`, a missing `SMOKE_URL` fails the run with a line naming it.

The VM's SSH port answers only from the UPC network and its VPN ([#134](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/134)), so a GitHub-hosted runner cannot reach the VM.
The jobs that act on the VM therefore run on a self-hosted runner on the VM itself, which connects out to GitHub over HTTPS and needs no inbound connection.
That runner is the production machine, so it may do as little as possible:

- It runs as its own user `github-runner`, which is not in the `docker` group, since that group is root on the VM.
- Its only sudo right is one rule: run `/opt/recommenditos/deploy.sh` as `recommenditos` with `deploy <SHA>` (and the token flag), `rollback` or `status`.
  sudo passes the arguments without a shell and drops the caller's environment, and `deploy.sh` refuses every other shape of arguments (`tests/test_deploy_script.py`).
  In an Ubuntu 20.04 container with sudo 1.8.31, the VM's release, the rule refused every other command tried on 2026-10-30: another program, another target user, `-s`, `-i`, `-e`, `-E`, and setting `STACK_DIR`, `BASH_ENV` or `LD_PRELOAD`.
- Its jobs check nothing out and run no code from the repository; the smoke check, which needs the repository and uv, runs on a GitHub-hosted runner.
- The repository is public, so a pull request from a fork could add a job for the runner's label; such a pull request runs the workflow files of its own merge commit.
  What stops it is the setting of step 1: a team member approves every fork pull request's workflows before they run, after reading its changes to `.github/`.
  `tests/test_workflow_runners.py` keeps `main` clean: it fails when any workflow but `deploy.yml` targets a self-hosted runner, or when a workflow that does has a trigger other than `workflow_run` of `main`, which runs main's copy of the workflow, and `workflow_dispatch`, which runs the copy of the ref chosen by someone with write access.

On 2026-10-30 the idle runner took about 135 MiB of the VM's 3.8 GiB (resident set: Runner.Listener 87 MiB, RunnerService.js 44, runsvc.sh 3); `systemctl status 'actions.runner.*'` on the VM shows it.
When the runner is offline, the deploy job waits in the queue for up to 24 hours before it fails, and later runs wait behind it; the same command shows whether it runs.

After the [bootstrap](#first-time-bootstrap-a-fresh-vm) and a first deploy by hand:

1. **Approval of fork pull requests**, before the runner exists: under **Settings**, **Actions**, **General**, **Approval for running fork pull request workflows from contributors**, choose **Require approval for all external contributors**, so no fork's workflow runs before a team member has read it.
   `gh api repos/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/permissions/fork-pr-contributor-approval --jq .approval_policy` answers `all_external_contributors` once it is set.
2. **The runner.** On a laptop, create a registration token, which is valid for one hour, then copy `deploy/` to the VM and install the runner; the script asks for the token and reads it without echo, so it appears on no command line:

    ```bash
    gh api -X POST repos/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runners/registration-token --jq .token
    scp -P 22052 -r deploy <admin>@<vm>:
    ssh -t -p 22052 <admin>@<vm> sudo bash deploy/install-runner.sh
    ```

    `install-runner.sh` is idempotent: it creates the user `github-runner`, downloads a pinned release of `actions/runner` and checks its SHA-256, installs the packages the runner needs, registers it with the label `recommenditos-vm`, installs it as a systemd service that starts at boot, and writes the sudoers rule after `visudo -cf` has accepted it; its last step runs `deploy.sh status` through that rule.
    It reads the token first, before any apt step, so a token piped on standard input is not swallowed by apt; with a terminal, it asks without echo.
    A second run asks for no token once the runner is registered.
    On focal, `installdependencies.sh` prints about 20 harmless `E: Unable to locate package` lines (libicu67 to libicu80, libssl3, liblttng-ust1) for the package names of other releases.
    The runner updates itself, so the pinned release is only the one it starts from.
    It then shows as **Idle** under **Settings**, **Actions**, **Runners**.
3. **The Environment `production`:** create it (**Settings**, **Environments**, **New environment**), or open it if a run has already created it, and limit **Deployment branches and tags** to `main`; `gh api repos/mlops-2627q1-mds-upc/MLOPS_Recommenditos/environments --jq '.environments[] | [.name, (.deployment_branch_policy | tostring)]'` shows both.
   It holds no secret: the deploy job pulls with its own token.
4. **The variables** (**Settings**, **Secrets and variables**, **Actions**, **Variables**): `SMOKE_URL`, the VM's public URL `http://<vm-host>:<port>` that `make smoke` checks, and then the switch `DEPLOY_TO_VM` = `true`.
5. **The first run:** run the workflow by hand with the SHA of the newest image, then check its summary and the [rollback drill](#every-deploy) on the VM: deploy a tag whose image does not start, or one whose smoke check fails, and link the run that put the previous tag back in [#198](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/198).

## External uptime check

Prometheus and Grafana run on the VM, so they cannot tell that the VM itself is unreachable.
Better Stack (formerly Better Uptime, [#226](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/226), [EDN-10](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)) therefore requests the API's public `/health` from outside, and its figure is the uptime that NFR-05 says is monitored and reported.

| What | Value |
|------|-------|
| Checked URL | `http://nattech.fib.upc.edu:40520/health`, plain HTTP, the URL the deploy workflow's smoke job also requests from a GitHub-hosted runner |
| Monitor | id `5183930`, type `status` (down on any answer but a 2xx), every 180 s, 15 s timeout, from the regions `eu` and `us` |
| Alert | an incident is meant to open only when the failure lasts 180 s (the confirmation period, so one lost packet or one slow answer sends nothing), and the account's team gets an email; it closes after 180 s of passing checks. A failure of a few seconds can still count, see the end of [Rehearsal of the alert path](#rehearsal-of-the-alert-path) |
| Status page | <https://recommenditos.betteruptime.com>, 90 days of history |
| Plan | free plan, as observed on the account: 3-minute checks, email alerts, a status page; the API refused advanced status-page settings (`hide_from_search_engines`) with HTTP 403 |

The setup is `tools/uptime_monitor.py`, so the configuration is reviewed like code and the account can be rebuilt from the repository.
It needs the team's Uptime API token (Better Stack, **Uptime**, **Settings**, **API tokens**) as `BETTERSTACK_API_TOKEN` in the gitignored `.env`; the script reads it from the environment only and never prints it.

```bash
set -a; . ./.env; set +a
uv run python -m tools.uptime_monitor apply --dry-run   # what would change
uv run python -m tools.uptime_monitor apply             # create or update; a second run says "unchanged"
```

The monitor, the status page and the status page's entry for the monitor are created when missing, and only the attributes that differ from `tools/uptime_monitor.py` are updated.
A change to the check, such as its interval, is a change to that file.
`apply` adopts a monitor only on the exact URL in the file, so a monitor made by hand on the same address with a trailing slash or another scheme would be duplicated, not adopted: delete it first in the Better Stack UI.

The figure for the report comes from the monitor's availability endpoint, for the period the report states (from the day the monitor was created, `2026-11-04`):

```bash
uv run python -m tools.uptime_monitor export --from 2026-11-04 --to 2026-12-15
```

It writes `reports/uptime/availability.json`: availability in percent, total downtime in seconds, and the number and the length of the incidents.
The status page shows the same figure per day.

### Rehearsal of the alert path

NFR-05 promises no unplanned downtime and agents may not stop production, so the API was not stopped.
A temporary second monitor with the same settings checked `http://nattech.fib.upc.edu:40520/v1/feedback`, which nginx answers with a 403, and was deleted afterwards (`tools/uptime_monitor.py create-monitor` and `delete-monitor`).
Times are UTC on 2026-11-04, from the incident's timeline in the API ([Better Stack API docs](https://betterstack.com/docs/uptime/api/); the timeline endpoint `GET /incidents/<id>/timeline` is not in Better Stack's API reference; it answers on the account, checked 2026-11-04):

| Event | Time |
|-------|------|
| Monitor `5183933` created, its first check fails with 403 | 13:25:37 |
| "Waiting for 3 minutes before starting the incident", the confirmation period begins | 13:28:08 |
| Incident `1047238502` is created in the API, "Sent an email to" the account owner | 13:31:11 |
| Better Stack records that the email was loaded; the email is in Lukas's inbox at 14:31 CET | 13:31:33 |

The email went out 5 min 34 s after the first failing check and 3 min 3 s after the confirmation period began.
Lukas confirmed it in his inbox (minute resolution): the "New incident started" email from `alerts@alerts.betterstack.com` arrived at 14:31 CET (13:31 UTC) and names "Started at: Nov 4, 2026 at 2:28pm CET" (13:28 UTC), the moment the confirmation period began, so the inbox time agrees with the API's timeline and the email came about 3 minutes after the incident's stated start.
The first failing check ran 2 min 31 s before that start.
The "Incident resolved" email, 2:32pm CET, "length 4 minutes", came from Better Stack closing the incident when the rehearsal monitor was deleted, not from a recovery.
For a real outage, expect the email 3 to 6 minutes after the API stops answering: up to one 180 s check interval until a check fails, plus the 180 s confirmation.
That is slow against the 30 s recovery target on purpose, so that a restart the VM does itself within 30 s normally opens no incident.
It is not a guarantee.
On 2026-11-08 at 07:03:26 and 13:45:26 UTC, a check fell into the roughly 5 s in which a deploy restarted the API, Better Stack confirmed the 503 from four or five other locations within 3 s, and the API answered again seconds later (nginx and API logs in the VM's journal).
Better Stack still counted each as an incident of about 3 minutes in the availability figure.
That happened in 2 of the 103 deploy runs from 2026-11-04 to 2026-12-10, not all of which restart the API.
Whether these two sent an email was not checked.

### Optional drill on the VM

An optional drill that a person runs on the VM, over SSH with the UPClink VPN connected, to see a real outage reach the inbox.
**Not run**, because NFR-05 promises no unplanned downtime and the rehearsal above has already shown the alert path:

```bash
ssh -p 22052 recommenditos@<vm>
docker compose stop api     # nginx answers 503 from now on
sleep 420                   # longer than the 180 s confirmation plus a 180 s check interval
docker compose start api
```

The email arrives after about 3 to 6 minutes, the incident closes after the next passing checks, and the outage counts against the figure; do it well before the presentation window of 2026-12-15.

## Lab checklist

The checklist was run on the VM on 2026-10-30 and its answers are in [#134](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/134) and in the [specification](specification.md#decisions-pending-confirmation).
Run it again on a new VM.

**1. What the VM is.** On the VM:

| What | Command | Result on 2026-10-30 |
|------|---------|----------------------|
| Operating system | `cat /etc/os-release` | Ubuntu 20.04.6 LTS |
| CPU architecture | `uname -m` | `x86_64`, the architecture a laptop builds for |
| CPU cores | `nproc` | 1 |
| RAM | `free -h` | 3.8 GiB (EDN-17 assumed 4 GB) |
| Disk | `df -h /` | 20 GB, 18 GB free before Docker (EDN-17) |
| sudo | `sudo -v && echo yes` | yes, as `alumne` |
| Docker | `docker --version; docker compose version` | not installed; 28.1.1 and 2.35.1 after the bootstrap |
| Outbound HTTPS, which the bootstrap needs | `curl -sI https://download.docker.com \| head -1` | allowed |
| Private or public address | `ip -4 addr show scope global` and `curl -s https://ifconfig.me` | internal 172.16.4.52, behind NAT |

**2. The three questions of #134.**

- *Is the VM reachable from the public internet, and on which ports?*
  Ask the lecturer which ports are forwarded.
  For each port, start a listener on the VM from an empty directory, with a timeout, as your own user: `cd "$(mktemp -d)" && timeout 300 python3 -m http.server <port>`; do not use `sudo`, which would serve the directory as root.
  Request it from a machine outside the UPC network, such as a laptop on a phone's hotspot: `curl -m 5 -sI http://<vm-host>:<port>/`.
  An answer means the port is reachable; a timeout means it is not.
  Stop the listener afterwards: a listener left in `alumne`'s home directory served it on port 8080 from 14:59 to 19:02 CET on 2026-10-30 and kept the first deploy's proxy from binding the port.
  Afterwards, the same `curl` against `/health` once the stack runs.
  Result: ports 40520 to 40529 reach the VM's 8080 to 8089 from the public internet.
- *Is there a host name we control enough to get a certificate for?*
  `hostname -f` on the VM, and `host <public address>` from outside, show the names that point to it.
  A certificate from Let's Encrypt needs port 80 of that name to reach the VM, so this is only yes if the first answer includes port 80 and the name is ours or the lecturer's to use.
  Result: no, the host name is shared and port 80 is not forwarded.
- *Can a GitHub-hosted runner reach the VM over SSH (NFR-13)?*
  A GitHub-hosted runner is one more machine on the public internet, so test from outside the UPC network as above: `ssh -o ConnectTimeout=5 -p <ssh-port> <admin>@<vm-host> true`.
  If that only works from inside the UPC network or through its VPN, the answer is no, and CD falls back to a self-hosted runner on the VM.
  Result: no, the SSH port answers only from the UPC network and UPClink.

**3. Deploy and check.**
Run the [bootstrap](#first-time-bootstrap-a-fresh-vm) and the [first deploy](#every-deploy), then the smoke check from outside the UPC network.
Finally check NFR-05's reboot case: `sudo reboot`, and time until `/health` answers 200 again; the 30 s count from when the VM is up, which `uptime -s` tells afterwards.
From UPClink the public URL does not answer ([The VM](#the-vm)), so poll over SSH through the proxy, or from the public internet.
Result on 2026-10-30: 19.8 s after `uptime -s` ([measurements](#the-stack)).

**4. Load test.**
Run the [load test on the VM](load-testing.md#run-it-on-the-vm): its results settle the targets of NFR-02 to NFR-04.

## Without sudo or without Docker

`bootstrap.sh` needs root for all four of its steps.
If Docker is already installed and our account is in the `docker` group, none of them is needed: copy `deploy.sh` (executable) into a directory of our own, copy `.env.template` there as `.env`, run `chmod 600 .env` because it holds the secrets, fill it in, and deploy as above, under our account; the stack files come with the release, out of its stack image, so `compose.yaml` and `nginx.conf` need no copy.
The stack runs without the journal access that `bootstrap.sh` sets up (the `systemd-journal` group and `/var/log/journal`); reading the containers' logs from the journal and keeping them across reboots need an admin to set it up.
If Docker is installed and we are not in the group, we ask the lecturer to add us; rootless Docker would also work, but it needs the `uidmap` package and subordinate IDs that only an admin can provide, and it cannot publish a port below 1024, so `HTTP_PORT` would move to 8080 or above.
If there is no Docker and no sudo, the fallback is the course demo's recipe in our home directory: uv installs Python and `uv sync --locked --no-default-groups` the runtime, the bundle is copied with `scp`, uvicorn runs on an unprivileged port under `systemd --user` or a `@reboot` cron entry, and nginx, without root, runs on an unprivileged port as well.
That loses the image as the unit we test and deploy, so we would ask for Docker before building it.

## Vulnerabilities and dependency updates

NFR-09 requires that a dependency with a known and fixable vulnerability does not reach the running system.
Three checks keep it that way.

**The image scan.**
`tools/image_scan.py` scans an image with [trivy](https://trivy.dev) for HIGH and CRITICAL vulnerabilities, in the Debian packages and in the Python packages of the virtual environment.
A finding with a fix available fails the job; one without a fix is counted in the summary and does not, so that a CVE of the base image that Debian has not patched yet does not block every pull request and every deploy.
CI's `Integration (Compose stack)` job scans every image of `deploy/compose.yaml`, on every pull request that changes the image, and CD scans them again before it pushes.
Both take the list from `docker compose --profile '*' config --images`, which names the images of the services behind a profile too, so the monitoring image of the replay is among them.
That makes eight images: the API and monitoring images the job built, nginx, Grafana, cAdvisor, node-exporter, Prometheus, and Alertmanager (`tools/image_scan.py` scans an image once, however many services use it).
The result, a table per image, goes into the job summary.
Before the scan, a canary scans `python:3.12.0-slim-bookworm` as published in October 2023, pinned by digest and pulled from Amazon ECR Public, or from Docker Hub when ECR answers with its pull limit, and fails the job unless the same scan finds fixable findings there (93 on 2026-10-22), so a scan that passes is evidence, as the gitleaks job's planted token is for NFR-15.
trivy is the release binary, pinned by version and SHA-256 in `.github/actions/setup-trivy`, not `aquasecurity/trivy-action`, whose tags an attacker moved to a credential stealer in March 2026 ([GHSA-69fq-xp46-6x23](https://github.com/aquasecurity/trivy/security/advisories/GHSA-69fq-xp46-6x23)).
Its archive comes from `github.com/aquasecurity/trivy/releases`, and the gitleaks archive of the `Secret scan (gitleaks)` job from `github.com/gitleaks/gitleaks/releases`, both through `.github/actions/install-release-binary`.
That action keeps the archive in the Actions cache, keyed on the tool, its version and its SHA-256, so a run that finds the entry makes no request to github.com/releases.
A run on `main` finds the entry an earlier run on `main` saved, and a pull request finds that one too, or else its own from an earlier run of the same pull request.
On `main`, CD starts only after CI has finished, so when CI's `Integration (Compose stack)` job installed trivy for the same commit, CD's scan restores the archive that job saved.
Unlike the uv cache, which only a push to `main` saves, a pull request saves this entry too: the two archives are about 58 MiB of the repository's 10 GB, and they keep a pull request's later runs off github.com/releases when `main` has no entry.
On a miss it downloads the archive with `curl --retry 8 --retry-all-errors --retry-max-time 300`, which retries every error, a 504 included, with a wait that doubles from 1 s to 128 s.
No new attempt starts after five minutes, but the last one may still run for its `--max-time 120`, so a download gives up after about seven minutes at worst, inside the timeout of each job that installs a binary (10 minutes for the secret scan, 20 for Integration, 30 for CD).
A 404, such as a mistyped version in the URL, is retried too and fails after about four minutes, each attempt in the log.
Minutes of retries would not have ridden out the two hours of 2026-11-08, when github.com/releases answered HTTP 504 for every repository ([#345](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/345)), but it does ride out a short outage, and a warm cache rides out a long one.
The archive is checked against the SHA-256 pinned in the workflow whether it came from the cache or the network, and a mismatch fails the step before anything is extracted, so the cache is a convenience and not a source of trust.
When the download still fails after the retries, the step fails with curl's last error, and so does the required job, as it did before: a binary that was never downloaded is not replaced by a different one.
The job saves the archive to the cache only when it succeeds, so a download that failed the check is never kept; an entry that is somehow bad is deleted under Actions, Caches in the repository settings, or by changing the version.
Its vulnerability database is downloaded on each run, in about 5 s in CI, rather than kept in the Actions cache: it is rebuilt every few hours, so a cached copy would be stale by the next run.
When one registry answers with a rate limit or a server error, trivy takes the database from the next one: `mirror.gcr.io`, then Amazon ECR Public, then `ghcr.io`.

To scan locally, with trivy installed:

```bash
GRAFANA_ADMIN_PASSWORD=x DISCORD_WEBHOOK_URL=x python3 tools/image_scan.py scan \
  $(docker compose -f deploy/compose.yaml config --images)
```

A local scan reuses the vulnerability database that trivy cached on your machine (by default under `~/.cache/trivy`) until trivy considers it expired, while CI downloads a new one on every run.
A cached database older than a CVE therefore lets the local scan pass while CI fails, as on 2026-11-05 with CVE-2026-109518.
Before you trust a clean local scan, run it with `TRIVY_CACHE_DIR` pointing at an empty directory (`TRIVY_CACHE_DIR=$(mktemp -d) python3 tools/image_scan.py scan ...`), which makes trivy download the current database, as CI does.

When the scan fails, update the base image or the package; Dependabot's pull request may already do so.
When no base image ships the fix yet but `trixie-security` does, the runtime stage upgrades that package by name with `apt-get install --only-upgrade`, not with a blanket `apt-get upgrade`, which would change every package that has an update rather than the one the scan names.
CD rebuilds that line on its first run after Debian publishes, as it does the rest of the apt line ([Continuous delivery](#continuous-delivery)), so a later fix to the same package reaches the next release too.
The runtime stages of both images take `zlib1g` `1:1.3.dfsg+really1.3.1-1+deb13u1` that way since 2026-11-07: the pinned base image (built 2026-11-05, the newest `python:3.12-slim-trixie` at the time) ships `1:1.3.dfsg+really1.3.1-1+b1`, which has CVE-2026-76844 and CVE-2026-85091 (both HIGH, [DSA-6613-1](https://security-tracker.debian.org/tracker/CVE-2026-85091)).
They take `libzstd1` `1.5.7+dfsg-1+deb13u1` the same way since 2026-11-30: the pinned base image and the newest one that day (built 2026-11-24) both ship `1.5.7+dfsg-1`, which has CVE-2026-124851 (HIGH, [DSA-6657-1](https://security-tracker.debian.org/tracker/CVE-2026-124851)).
The step stays after the base image ships these fixes: `trixie-security` gets a fix to `libzstd1` or `zlib1g` before the base image does, and the step is what takes the next one, while on a base that already has the fixes it upgrades nothing and costs one apt download per rebuild of its layer.
If neither is possible yet, accept the finding in `.trivyignore`: the vulnerability ID with an expiry date (`CVE-2026-12345 exp:2026-12-31`), after which trivy reports it again, and a comment line above it that says why the risk is accepted.
The scan refuses an entry without either.
The entries there now, for the exporters, Grafana's bundled plugins, Go's `x/net/html`, and transformers, were re-checked against their advisories on 2026-11-07 (#286), the OpenFGA and OpenSSL entries when they were added on 2026-12-01, and expire on 2027-01-31, after the final presentation of 2026-12-15 and the end of the course, so that the scan cannot turn main red while the project is graded.
On 2026-10-30 the API image had no fixable HIGH or CRITICAL finding and 44 without a fix, all in Debian packages.
The nginx image is the slim variant, `nginx/nginx-unprivileged:1.30-alpine-slim`: nginx with its core modules only, without the optional modules, their libraries (such as fontconfig and libexpat) and curl, none of which the proxy uses.
On 2026-11-03 the slim image of `nginxinc/nginx-unprivileged`, the repository the pin named then, had no finding, where `1.30-alpine` had two fixable ones in libexpat and three accepted in `.trivyignore` (brotli-libs, curl and libcurl).
On 2026-11-07 the database added fixable findings in its musl and zlib, and in the same packages of cAdvisor's Alpine layer, that no rebuilt image of either tag shipped then; `.trivyignore` accepted them until no image matched them any more.
By 2026-11-23 it listed six more in nginx 1.30.6, four CRITICAL and two HIGH, all fixed in 1.30.7, and the scan failed.
Upstream had moved to `nginx/nginx-unprivileged` on 2026-10-20 ([nginx/docker-nginx-unprivileged#428](https://github.com/nginx/docker-nginx-unprivileged/pull/428)) and archived `nginxinc/nginx-unprivileged`, so the pin moved there too, to nginx 1.30.8.
With the database of 2026-11-30 the scan finds nothing in that image, fixable or accepted, and neither it nor cAdvisor v0.61.0 has the musl and zlib findings, whose entries are gone.
Below the severities the scan fails on, both still have CVE-2026-4738 (MEDIUM, zlib 1.3.2-r1, fixed in 1.4-r0).
The Dependabot rule that keeps nginx on its stable branch names the new repository too.
On 2026-11-11 the database added fixable findings in cAdvisor's krb5-libs, which `.trivyignore` accepted because nothing that runs in the container loads Kerberos.
cAdvisor v0.61.0 ships krb5-libs 1.22.3-r0 with the fixes, and the entries are gone.
With the database of 2026-12-01 it still has the Go findings accepted for the exporters.
On 2026-12-02 the database added two fixable findings in cAdvisor v0.61.1, the nginx proxy and Grafana 13.3.2: CVE-2026-140044 in busybox and CVE-2026-107494 in libssl3 and libcrypto3, fixed in Alpine that day and in no rebuilt image yet.
`.trivyignore` accepts them because no container runs OpenRC or `httpd`, nginx listens on plain HTTP without QUIC, and neither Go binary links OpenSSL.
On 2026-12-11 the database added CVE-2026-116591, a crash of the zstd decoder in `klauspost/compress` on crafted input, fixed in 1.20.2, which neither cAdvisor v0.61.1 nor the Loki and MySQL plugins of Grafana 13.3.2 ship.
`.trivyignore` accepts it because cAdvisor decompresses nothing a client sends and both plugins are off.

**The Dockerfile lint.**
[hadolint](https://github.com/hadolint/hadolint) checks the `Dockerfile` in the pre-commit hook and in CI's required `Lint & format` job.
Its one kind of exception, DL3008 for a Debian package installed or upgraded without a pinned version (`libgomp1` in the `Dockerfile`, the upgrade of `libzstd1` and `zlib1g` in the `Dockerfile` and `monitoring/Dockerfile`, the TeX Live image's tools in `reports/latex/Dockerfile`), carries its reason beside each: Debian removes a package version from its archive with every security update, so a pinned version would break the build instead of patching it.

**Dependabot.**
`.github/dependabot.yml` proposes updates every Monday for the GitHub Actions, the images of the `Dockerfile`, of `deploy/compose.yaml` and of the report's TeX Live image (`reports/latex/Dockerfile`), and `uv.lock`, one grouped pull request per ecosystem, with titles such as `chore(deps): bump the docker group with 2 updates`.
Every image is pinned by tag and digest (`python:3.12-slim-trixie@sha256:...`), so a rebuild starts from the bytes the last scan saw, and Dependabot moves both; a base image rebuilt under the same tag with Debian's security fixes is a new digest and so a pull request too, whose integration job scans the new image.
Python's minor version and nginx's stable branch are not moved: those are changes of their own.
In `/monitoring`, major updates of numpy, pandas, and pyarrow are not proposed either, as Alibi Detect 0.13 needs numpy 1 and pandas 2.
The actions are pinned by commit SHA with the release in a comment, which Dependabot moves the same way.

## What M5 adds

- Continuous deployment to the VM: the `Deploy` workflow and `deploy.sh` with its rollback are built and rehearsed against the local stack ([Every deploy](#every-deploy)), and run on the VM since 2026-10-30.
  The bootstrap, the first deploy, CD through the self-hosted runner, the rollback drill by hand and NFR-05's reboot check are done ([#134](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/134), [#198](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/198), measurements in [The stack](#the-stack)) (NFR-13, FR-15).
  In the pipeline's smoke-failure drill ([run 41135373351](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/41135373351)), `SMOKE_URL` pointed at a closed port while the merge of #234 deployed `fad73a7`: the smoke check failed and the rollback job put `a09f496` back 46 s after the deploy.
  A rollback leaves no previous tag, because the deploy before it removed the image two deploys back, so a second rollback in a row needs a deploy first.
- The containers are hardened ([#200](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/200)): a read-only root file system, no capabilities, `no-new-privileges`, and limits on memory and processes, as [the Compose bullet above](#the-stack) describes and the integration suite checks.
