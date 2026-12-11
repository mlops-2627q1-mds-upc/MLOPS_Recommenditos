# NFR-02 latency run on the VM, full stack, release ed44ebc

Run 2026-12-02 from the laptop over UPClink, as `recommenditos` on nattech.fib.upc.edu:22052, following the run prompt of 2026-12-02.
`<RELEASE>` = `ed44ebc1c8d16b85cf7fe0350f632000bec282ba` throughout.
Values are measured unless marked inferred.

**Verdict: NFR-02 met on all three endpoints, in one valid run with 0 errors at 20.30 requests/s.**

| Endpoint | p95 (Locust) | NFR-02 limit | Verdict |
|---|---|---|---|
| `/v1/predict` | 180 ms | 250 ms | met |
| `/v1/price-range` | 160 ms | 300 ms | met |
| `/v1/comparables` | 20 ms | 300 ms | met |

The run is valid: the release stayed `ed44ebc`, the API's RestartCount stayed 0 with the same StartedAt, no container restarted, and no alert was pending or firing before, during, or 2 minutes after the run.

## Deviations from the prompt (both approved by Lukas in the session)

1. **Step L found no clone.** The prompt's `find "$HOME" -maxdepth 6` misses the clone, whose `.git` is at depth 7 (`~/Documents/Studium/Master/UPC/MLOps/MLOPS_Recommenditos/.git`). The same loop with `-maxdepth 8` listed exactly that one clone, with `.dvc/config.local`. Lukas chose to use it and go on. Fix for later prompts: `-maxdepth 8`.
2. **Step 0.4 was run by Lukas in his own terminal**, because this session cannot take the interactive sudo prompt. He ran the two documented commands unchanged. `scp` showed 100 % of 28 KB, and `ssh -t` closed after the sudo prompt with no error. Step 0.5 then checked the result.

## Record (section 3)

- **Release:** `running: ed44ebc1c8d16b85cf7fe0350f632000bec282ba`, api `(healthy)`, before and after the run. The previous tag is `50d13c9ff1f9435bc37795df075badbb094a7862`, and the stack is `47448f5d435d1bf8`.
- **Model (`/health`):** `{"variant":"lgbm-basic","version":"aacc0854dc20653b5f6d47ed078a9a72","trained_at":"2026-11-14T16:38:24+00:00"}`, `price_range: true`, comparables `8d7cbe4c5e128b790340d3e2f9f732ca` with 72,830 listings. `dvc.lock` at the release records `aacc0854dc20653b5f6d47ed078a9a72.dir`, which matches.
- **Machine:** `nproc` 1, `free -h` total 3.8 GiB (0 swap).
- **Time (UTC):** the PID started at 16:29:04 (`run.py` `started_at` 16:29:06), then the 60 s idle baseline. Locust ran from 16:30:09 to 16:35:08 (`--run-time limit reached`, exit code 0). The process list was empty at the check at 16:36:12. Post-run `date -u` was 16:36:28.
- **Monitor job:** passes ended at 16:13:10 and 16:28:12. The run started after the 16:28 pass. The next pass was due at about 16:43, after the run (inferred from the 900 s interval).
- **Restart baseline:** api `0 2026-12-02T15:42:59.806924785Z` before, during (every minute check), and after.
- **Throughput:** 20.30 of 20 requests/s (6091 requests in 300 s), sustained (at least 95 %).

| Endpoint | Requests | Errors | p50 | p95 | p99 | Within 250 ms (`/metrics`) | Within 300 ms |
|---|---|---|---|---|---|---|---|
| /v1/predict | 3693 | 0 (0.00 %) | 63 ms | 180 ms | 290 ms | 98.10 % | 99.21 % |
| /v1/price-range | 1208 | 0 (0.00 %) | 52 ms | 160 ms | 290 ms | 98.51 % | 99.25 % |
| /v1/comparables | 1190 | 0 (0.00 %) | 5 ms | 20 ms | 29 ms | 100.00 % | 100.00 % |
| Aggregated | 6091 | 0 (0.00 %) | 53 ms | 160 ms | 270 ms | | |

- **API container (`docker stats`, 120 samples):** memory max 306 MiB, mean 292 MiB; CPU mean 59 %, max 89 % of the one core.
- **Locust's own CPU:** mean 3 %, max 34 %.
- **Load average** before [0.03, 0.05, 0.07], after [1.42, 0.81, 0.40].
- **Energy (CodeCarbon, whole machine, cpu_load method):** 3519 J over 302 s (11.7 W), 0.578 J per request. The idle baseline was 10.4 W, so 0.061 J per request above idle.
- **Prediction log (exactly once):** 6091 answered, 6091 logged, missing 0, unexpected 0, duplicated 0: **yes**. The rows stay, with `client = 'loadtest'`.
- **Status counts from Prometheus** (`http_requests_total` on `/v1/...`): 200 rose from 3 to 6094 (+6091). 422 stayed at 1 and 413 at 1 (both from before the run). So the run had no 4xx or 5xx answers. In the first minute of load the counts were +1530 for 200 and +0 errors (checks at 16:30:20 and 16:31:29).
- **Alerts:** `{"alerts":[]}` at the precondition check (16:14:22), at the baseline (16:28:53), at every minute check, and at 16:37:40. That is about 1.7 min after Locust stopped, and about 1.5 min after `run.py` finished (inferred). No Discord reaction was needed or made.
- **Disk free (`df -B1 /`):** 8,952,877,056 at the precondition check; 8,799,666,176 at the baseline, after checkout, venv and bodies; lowest during the run 8,723,640,320 (16:36:12); after clean-up 8,777,191,424. Never near the 4.5 GB abort line.
- **Raw data:** `vm-2026-12-02-full-stack-workers-1-locust.json` (Locust's own statistics), `vm-2026-12-02-full-stack-workers-1.json` and `.md` (`run.py`), and `loadtest-final.log`, all in this directory, `reports/loadtest/` (the log as `vm-2026-12-02-full-stack-workers-1.log`). `run.py` writes no Locust CSV (`--json-file` only), so there is no raw CSV and none was made. The JSON is the raw record. A grep of the four files for token, secret, password, webhook and discord patterns found nothing.

## Anything unexpected

- No abort condition happened.
- The laptop's `make loadtest-bodies` warned that `lgbm-basic` was trained with numpy 2.5.4 and runs with 2.5.5 there. That concerns only the laptop's body generation, not the served API. The run had 0 errors from the bodies.
- Every SSH login printed `sign_and_send_pubkey: signing failed for ED25519 "<HOME>/.ssh/id_ed25519" from agent: agent refused operation`, then succeeded with another agent key. This is about the laptop's agent, not the VM. These lines are left out of the outputs below.
- CodeCarbon logged `Multiple instances of codecarbon are allowed to run at the same time` at start, a warning only.

## Clean-up

- **VM, removed:** `~/loadtest-final`, `~/loadtest-final.log`, `~/loadtest-final.pid`. uv was already there (`uv-existed`), so `~/.local/bin/uv` and `~/.local/share/uv` stay.
- **VM, left in place as the prompt says:** `/opt/recommenditos/deploy.sh.pre-ed44ebc` (27,981 bytes, the old script, sha256 `5770a88b...`), uv's download cache `~/.cache/uv` (326 MB), `~/.local/share/uv` (109 MB, pre-existing). There is no `/tmp/loadtest-*`. The prediction-log rows stay.
- **Laptop:** worktree `/tmp/latency-run-wt` removed with `git worktree remove --force`, including its copy of `.dvc/config.local`. `/tmp/deploy.sh.ed44ebc` was removed in step 0.6. `<LAPTOP_REPO>` stays on `main` with a clean `git status`. Only `git fetch origin` touched it.
- **Disk free after clean-up:** 8,777,191,424 bytes (8.78 GB) at 16:38:08 UTC.
- No SSH tunnel was opened, and no SSH process to the VM is left.

## Outputs

### Step L
```text
$ step L find
$ command -v uv
<HOME>/.local/bin/uv
[exit 0]
$ same loop with -maxdepth 8 (diagnosis only)
<LAPTOP_REPO>  origin=https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos.git  config.local=yes
$ git -C <LAPTOP_REPO> fetch origin
From https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos
   849c966..ed44ebc  main       -> origin/main
   79b7f7e..c684236  docs/finalize-final-report -> origin/docs/finalize-final-report
[exit 0]
$ git -C <LAPTOP_REPO> cat-file -t ed44ebc1c8d16b85cf7fe0350f632000bec282ba
commit
[exit 0]
```

### Step 0
```text
=== step 0.1
deploy.sh: the api container runs ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<RELEASE> (healthy)
deploy.sh: the stack files are /opt/recommenditos/stacks/47448f5d435d1bf8
deploy.sh: the previous tag is 50d13c9ff1f9435bc37795df075badbb094a7862
running: ed44ebc1c8d16b85cf7fe0350f632000bec282ba
5770a88b86a2e49d0d6441abacc8e79ff866876212c98302f90e3793f3ecf0ba  deploy.sh
-rwxr-xr-x 1 recommenditos recommenditos 27981 Nov  8 14:37 deploy.sh
[exit 0]
=== step 0.2
$ git -C <LAPTOP_REPO> show ed44ebc1c8d16b85cf7fe0350f632000bec282ba:deploy/deploy.sh > /tmp/deploy.sh.ed44ebc && sha256sum /tmp/deploy.sh.ed44ebc && bash -n /tmp/deploy.sh.ed44ebc
5794f6c8456239e4141f68d35c3701d88ba1a499a870ce2678bf9981f94dad6b  /tmp/deploy.sh.ed44ebc
[exit 0]
-rw-rw-r-- 1 <USER> <USER> 28364 Dec  2 17:09 /tmp/deploy.sh.ed44ebc
=== step 0.4: run by Lukas in his own terminal (scp 100% 28KB; ssh -t closed after the sudo prompt, no error shown)
=== step 0.5
$ ssh ... 'cd /opt/recommenditos && sha256sum deploy.sh && ls -l deploy.sh && bash -n deploy.sh && ./deploy.sh status'
5794f6c8456239e4141f68d35c3701d88ba1a499a870ce2678bf9981f94dad6b  deploy.sh
-rwxr-xr-x 1 recommenditos recommenditos 28364 Dec  2 17:13 deploy.sh
deploy.sh: the api container runs ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<RELEASE> (healthy)
deploy.sh: the stack files are /opt/recommenditos/stacks/47448f5d435d1bf8
deploy.sh: the previous tag is 50d13c9ff1f9435bc37795df075badbb094a7862
running: ed44ebc1c8d16b85cf7fe0350f632000bec282ba
[exit 0]
ls: cannot access '.deploy.sh.new': No such file or directory
-rwxr-xr-x 1 recommenditos recommenditos 27981 Nov  8 14:37 deploy.sh.pre-ed44ebc
5770a88b86a2e49d0d6441abacc8e79ff866876212c98302f90e3793f3ecf0ba  deploy.sh.pre-ed44ebc
$ sha256sum /tmp/deploy.sh.ed44ebc (laptop)
5794f6c8456239e4141f68d35c3701d88ba1a499a870ce2678bf9981f94dad6b  /tmp/deploy.sh.ed44ebc
=== step 0.6
$ rm /tmp/deploy.sh.ed44ebc
[exit 0]
$ (extra) ssh -o BatchMode=yes <OTHER_USER>@... ls -l deploy.sh
ls: cannot access 'deploy.sh': No such file or directory
```

### Section 1, preconditions
```text
=== 1.1
$ ./deploy.sh status
deploy.sh: the api container runs ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<RELEASE> (healthy)
deploy.sh: the stack files are /opt/recommenditos/stacks/47448f5d435d1bf8
deploy.sh: the previous tag is 50d13c9ff1f9435bc37795df075badbb094a7862
running: ed44ebc1c8d16b85cf7fe0350f632000bec282ba
[exit 0]

$ curl -s http://localhost:8080/health
{"status":"ok","model":{"variant":"lgbm-basic","version":"aacc0854dc20653b5f6d47ed078a9a72","trained_at":"2026-11-14T16:38:24+00:00"},"price_range":true,"comparables":{"version":"8d7cbe4c5e128b790340d3e2f9f732ca","listings":72830}}[exit 0]


=== 1.2
$ docker ps -a --format {{.Names}} {{.Status}}
recommenditos-monitor-1 Up 31 minutes
recommenditos-api-1 Up 31 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 23 hours (healthy)
recommenditos-node-exporter-1 Up 23 hours (healthy)
[exit 0]

=== 1.3
$ docker inspect -f {{.RestartCount}} {{.State.StartedAt}} recommenditos-api-1
0 2026-12-02T15:42:59.806924785Z
[exit 0]

=== 1.4
$ docker exec recommenditos-prometheus-1 wget -qO- http://127.0.0.1:9090/api/v1/alerts
{"status":"success","data":{"alerts":[]}}[exit 0]


=== 1.5
$ pgrep -af Runner.Worker|deploy.sh|docker compose|locust|uv
[exit 1]

$ uptime
 17:14:22 up 32 days, 18:31,  0 users,  load average: 0.12, 0.12, 0.09
[exit 0]

=== 1.6
$ df -B1 /
Filesystem       1B-blocks        Used  Available Use% Mounted on
/dev/vda1      20617822208 11648167936 8952877056  57% /
[exit 0]

=== 1.7
$ docker logs --timestamps --tail 20 recommenditos-monitor-1
2026-12-02T15:43:07.085495000Z error and coverage computed for 0 windows not yet final
2026-12-02T15:43:07.085797000Z open window: 2 of 1000 requests
2026-12-02T15:58:09.051728000Z error and coverage computed for 0 windows not yet final
2026-12-02T15:58:09.052230000Z open window: 2 of 1000 requests
2026-12-02T16:13:10.564444000Z error and coverage computed for 0 windows not yet final
2026-12-02T16:13:10.564971000Z open window: 2 of 1000 requests
[exit 0]

=== 1.8
$ date -u
Wed 02 Dec 2026 04:14:22 PM UTC
[exit 0]

```

### Model check and setup (the 68-line package list of `uv sync` on the VM is shortened)
```text
=== model check
$ git -C <LAPTOP_REPO> show <RELEASE>:dvc.lock | awk ...
aacc0854dc20653b5f6d47ed078a9a72.dir
$ ssh ... 'curl -s http://localhost:8080/health'
{"status":"ok","model":{"variant":"lgbm-basic","version":"aacc0854dc20653b5f6d47ed078a9a72","trained_at":"2026-11-14T16:38:24+00:00"},"price_range":true,"comparables":{"version":"8d7cbe4c5e128b790340d3e2f9f732ca","listings":72830}}

config.local present: yes
=== setup VM
$ (check) test -e ~/loadtest-final / ~/loadtest-final.pid
ls: cannot access '/opt/recommenditos/loadtest-final': No such file or directory
ls: cannot access '/opt/recommenditos/loadtest-final.pid': No such file or directory
$ uv check/install
uv-existed
$ clone + checkout + uv sync --locked --only-group loadtest
Cloning into '/opt/recommenditos/loadtest-final'...
Note: switching to 'ed44ebc1c8d16b85cf7fe0350f632000bec282ba'.

You are in 'detached HEAD' state. You can look around, make experimental
changes and commit them, and you can discard any commits you make in this
state without impacting any branches by switching back to a branch.

If you want to create a new branch to retain commits you create, you may
do so (now or later) by using -c with the switch command. Example:

  git switch -c <new-branch-name>

Or undo this operation with:

  git switch -

Turn off this advice by setting config variable advice.detachedHead to false

HEAD is now at ed44ebc fix(deploy): go back after a failed deploy when its history line cannot be written (#410)
Using CPython 3.12.16
Creating virtual environment at: .venv
Resolved 303 packages in 39ms
Downloading pydantic-core (2.2MiB)
Downloading numpy (15.0MiB)
Downloading pandas (11.5MiB)
Downloading brotli (1.4MiB)
 Downloaded brotli
 Downloaded pydantic-core
 Downloaded pandas
 Downloaded numpy
Prepared 7 packages in 1.08s
Installed 68 packages in 599ms
 + ... (68 packages, among them locust==2.47.0 and codecarbon==3.3.3)
[exit 0]
ed44ebc1c8d16b85cf7fe0350f632000bec282ba
43:CLIENT_HEADER = "X-Client"
117:        self.client.post(path, json=body, name=path, headers={CLIENT_HEADER: "loadtest"})
=== setup laptop
$ git worktree add /tmp/latency-run-wt <RELEASE> && cp config.local && uv sync && uv run dvc pull data/processed/test.parquet models/lgbm-basic && make loadtest-bodies && scp bodies.jsonl
Preparing worktree (detached HEAD ed44ebc)
HEAD is now at ed44ebc fix(deploy): go back after a failed deploy when its history line cannot be written (#410)
A       models/lgbm-basic/
A       data/processed/test.parquet
8 files fetched and 7 files added
uv run python -m tools.loadtest.bodies
2026-12-02 17:15:56.876 +01:00 | DEBUG    | recommenditos.modeling.model:_warn_about_library_versions:1967 - 'lgbm-basic' was trained with python 3.12.3 and runs on python 3.12.13: a patch release, not worth a warning.
2026-12-02 17:15:56.876 +01:00 | WARNING  | recommenditos.modeling.model:_warn_about_library_versions:1974 - 'lgbm-basic' was trained with numpy 2.5.4 -> 2.5.5. Its predictions may differ from the metrics recorded for it; retrain to make the two comparable.
2000 bodies from /tmp/latency-run-wt/data/processed/test.parquet written to /tmp/latency-run-wt/data/interim/loadtest/bodies.jsonl
[exit 0]
2000 /tmp/latency-run-wt/data/interim/loadtest/bodies.jsonl
```

### Baseline before the start
```text
$ ./deploy.sh status
deploy.sh: the api container runs ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<RELEASE> (healthy)
deploy.sh: the stack files are /opt/recommenditos/stacks/47448f5d435d1bf8
deploy.sh: the previous tag is 50d13c9ff1f9435bc37795df075badbb094a7862
running: ed44ebc1c8d16b85cf7fe0350f632000bec282ba
[exit 0]

$ docker inspect -f {{.RestartCount}} {{.State.StartedAt}} recommenditos-api-1
0 2026-12-02T15:42:59.806924785Z
[exit 0]

$ nproc
1
[exit 0]

$ free -h
              total        used        free      shared  buff/cache   available
Mem:          3.8Gi       823Mi       282Mi        31Mi       2.7Gi       2.7Gi
Swap:            0B          0B          0B
[exit 0]

$ df -h /
Filesystem      Size  Used Avail Use% Mounted on
/dev/vda1        20G   11G  8.2G  58% /
[exit 0]

$ df -B1 /
Filesystem       1B-blocks        Used  Available Use% Mounted on
/dev/vda1      20617822208 11801378816 8799666176  58% /
[exit 0]

$ date -u
Wed 02 Dec 2026 04:28:53 PM UTC
[exit 0]

$ docker logs --timestamps --tail 4 recommenditos-monitor-1
2026-12-02T16:13:10.564444000Z error and coverage computed for 0 windows not yet final
2026-12-02T16:13:10.564971000Z open window: 2 of 1000 requests
2026-12-02T16:28:12.270573000Z error and coverage computed for 0 windows not yet final
2026-12-02T16:28:12.271159000Z open window: 2 of 1000 requests
[exit 0]

--- minute check without its first ps line
Wed 02 Dec 2026 04:28:53 PM UTC
tail: cannot open '/opt/recommenditos/loadtest-final.log' for reading: No such file or directory
/dev/vda1      20617822208 11801378816 8799666176  58% /
recommenditos-monitor-1 Up 45 minutes
recommenditos-api-1 Up 45 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796228933.319,"3"]},{"metric":{"status":"422"},"value":[1796228933.319,"1"]},{"metric":{"status":"413"},"value":[1796228933.319,"1"]}]}}
```

### Start
```text
=== start
Wed Dec  2 04:29:04 PM UTC 2026
    PID    PPID     SID COMMAND
3540230 3540229 3540230 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
[exit 0]
```

### Minute checks
```text
=== minute check 1
    PID    PPID     SID ELAPSED COMMAND
3540230       1 3540230      12 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230      11 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
Wed 02 Dec 2026 04:29:17 PM UTC
[codecarbon INFO @ 17:29:06] offline tracker init
[codecarbon WARNING @ 17:29:06] Multiple instances of codecarbon are allowed to run at the same time.
/dev/vda1      20617822208 11817041920 8784003072  58% /
recommenditos-monitor-1 Up 46 minutes
recommenditos-api-1 Up 46 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796228957.151,"3"]},{"metric":{"status":"422"},"value":[1796228957.151,"1"]},{"metric":{"status":"413"},"value":[1796228957.151,"1"]}]}}
=== minute check 2
    PID    PPID     SID ELAPSED COMMAND
3540230       1 3540230      76 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230      75 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540940 3540235 3540230      12 /opt/recommenditos/loadtest-final/.venv/bin/python -m locust -f /opt/recommenditos/loadtest-final/tools/loadtest/locustfile.py --headless --host http://localhost:8080 -u 80 -r 80 -t 300s --rate 20.0 --bodies /opt/recommenditos/loadtest-final/data/interim/loadtest/bodies.jsonl --request-ids /tmp/loadtest-fvh41vdl/request-ids.txt --json-file reports/loadtest/vm-2026-12-02-full-stack-workers-1-locust --only-summary --exit-code-on-error 0 --stop-timeout 30
Wed 02 Dec 2026 04:30:20 PM UTC
[2026-12-02 17:30:09,365] shazam/INFO/locust.main: Run time limit set to 300 seconds
[2026-12-02 17:30:09,463] shazam/INFO/locust.runners: Ramping to 80 users at a rate of 80.00 per second
[2026-12-02 17:30:09,468] shazam/INFO/locust.runners: All users spawned: {"Seller": 80} (80 total users)
/dev/vda1      20617822208 11834228736 8766816256  58% /
recommenditos-monitor-1 Up 47 minutes
recommenditos-api-1 Up 47 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796229020.507,"38"]},{"metric":{"status":"422"},"value":[1796229020.507,"1"]},{"metric":{"status":"413"},"value":[1796229020.507,"1"]}]}}
=== minute check 3
    PID    PPID     SID ELAPSED COMMAND
3540230       1 3540230     145 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230     144 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540940 3540235 3540230      81 /opt/recommenditos/loadtest-final/.venv/bin/python -m locust -f /opt/recommenditos/loadtest-final/tools/loadtest/locustfile.py --headless --host http://localhost:8080 -u 80 -r 80 -t 300s --rate 20.0 --bodies /opt/recommenditos/loadtest-final/data/interim/loadtest/bodies.jsonl --request-ids /tmp/loadtest-fvh41vdl/request-ids.txt --json-file reports/loadtest/vm-2026-12-02-full-stack-workers-1-locust --only-summary --exit-code-on-error 0 --stop-timeout 30
Wed 02 Dec 2026 04:31:29 PM UTC
[2026-12-02 17:30:09,365] shazam/INFO/locust.main: Run time limit set to 300 seconds
[2026-12-02 17:30:09,463] shazam/INFO/locust.runners: Ramping to 80 users at a rate of 80.00 per second
[2026-12-02 17:30:09,468] shazam/INFO/locust.runners: All users spawned: {"Seller": 80} (80 total users)
/dev/vda1      20617822208 11840987136 8760057856  58% /
recommenditos-monitor-1 Up 48 minutes
recommenditos-api-1 Up 48 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796229089.447,"1568"]},{"metric":{"status":"422"},"value":[1796229089.447,"1"]},{"metric":{"status":"413"},"value":[1796229089.447,"1"]}]}}
=== minute check 4
    PID    PPID     SID ELAPSED COMMAND
3540230       1 3540230     214 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230     213 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540940 3540235 3540230     150 /opt/recommenditos/loadtest-final/.venv/bin/python -m locust -f /opt/recommenditos/loadtest-final/tools/loadtest/locustfile.py --headless --host http://localhost:8080 -u 80 -r 80 -t 300s --rate 20.0 --bodies /opt/recommenditos/loadtest-final/data/interim/loadtest/bodies.jsonl --request-ids /tmp/loadtest-fvh41vdl/request-ids.txt --json-file reports/loadtest/vm-2026-12-02-full-stack-workers-1-locust --only-summary --exit-code-on-error 0 --stop-timeout 30
3542743 3540235 3540230       1 docker stats --no-stream --format {{.MemUsage}}|{{.CPUPerc}} 90eceafd173b
Wed 02 Dec 2026 04:32:38 PM UTC
[2026-12-02 17:30:09,365] shazam/INFO/locust.main: Run time limit set to 300 seconds
[2026-12-02 17:30:09,463] shazam/INFO/locust.runners: Ramping to 80 users at a rate of 80.00 per second
[2026-12-02 17:30:09,468] shazam/INFO/locust.runners: All users spawned: {"Seller": 80} (80 total users)
/dev/vda1      20617822208 11855470592 8745574400  58% /
recommenditos-monitor-1 Up 49 minutes
recommenditos-api-1 Up 49 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796229158.570,"2818"]},{"metric":{"status":"422"},"value":[1796229158.570,"1"]},{"metric":{"status":"413"},"value":[1796229158.570,"1"]}]}}
=== minute check 5
    PID    PPID     SID ELAPSED COMMAND
3540230       1 3540230     290 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230     289 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540940 3540235 3540230     226 /opt/recommenditos/loadtest-final/.venv/bin/python -m locust -f /opt/recommenditos/loadtest-final/tools/loadtest/locustfile.py --headless --host http://localhost:8080 -u 80 -r 80 -t 300s --rate 20.0 --bodies /opt/recommenditos/loadtest-final/data/interim/loadtest/bodies.jsonl --request-ids /tmp/loadtest-fvh41vdl/request-ids.txt --json-file reports/loadtest/vm-2026-12-02-full-stack-workers-1-locust --only-summary --exit-code-on-error 0 --stop-timeout 30
3543656 3540235 3540230       2 docker stats --no-stream --format {{.MemUsage}}|{{.CPUPerc}} 90eceafd173b
Wed 02 Dec 2026 04:33:54 PM UTC
[2026-12-02 17:30:09,365] shazam/INFO/locust.main: Run time limit set to 300 seconds
[2026-12-02 17:30:09,463] shazam/INFO/locust.runners: Ramping to 80 users at a rate of 80.00 per second
[2026-12-02 17:30:09,468] shazam/INFO/locust.runners: All users spawned: {"Seller": 80} (80 total users)
/dev/vda1      20617822208 11861741568 8739303424  58% /
recommenditos-monitor-1 Up 50 minutes
recommenditos-api-1 Up 50 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796229234.515,"4300"]},{"metric":{"status":"422"},"value":[1796229234.515,"1"]},{"metric":{"status":"413"},"value":[1796229234.515,"1"]}]}}
=== minute check 6
    PID    PPID     SID ELAPSED COMMAND
3540230       1 3540230     358 /opt/recommenditos/.local/bin/uv run --no-sync python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540235 3540230 3540230     357 /opt/recommenditos/loadtest-final/.venv/bin/python -m tools.loadtest.run --host http://localhost:8080 --rate 20 --duration 5m --out reports/loadtest/vm-2026-12-02-full-stack-workers-1 --note VM run on ed44ebc1c8d16b85cf7fe0350f632000bec282ba: 1 vCPUs, 3.8Gi RAM, Locust on the VM, full stack of eight services up, one worker.
3540940 3540235 3540230     294 /opt/recommenditos/loadtest-final/.venv/bin/python -m locust -f /opt/recommenditos/loadtest-final/tools/loadtest/locustfile.py --headless --host http://localhost:8080 -u 80 -r 80 -t 300s --rate 20.0 --bodies /opt/recommenditos/loadtest-final/data/interim/loadtest/bodies.jsonl --request-ids /tmp/loadtest-fvh41vdl/request-ids.txt --json-file reports/loadtest/vm-2026-12-02-full-stack-workers-1-locust --only-summary --exit-code-on-error 0 --stop-timeout 30
Wed 02 Dec 2026 04:35:02 PM UTC
[2026-12-02 17:30:09,365] shazam/INFO/locust.main: Run time limit set to 300 seconds
[2026-12-02 17:30:09,463] shazam/INFO/locust.runners: Ramping to 80 users at a rate of 80.00 per second
[2026-12-02 17:30:09,468] shazam/INFO/locust.runners: All users spawned: {"Seller": 80} (80 total users)
/dev/vda1      20617822208 11867832320 8733212672  58% /
recommenditos-monitor-1 Up 51 minutes
recommenditos-api-1 Up 52 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up About an hour (healthy)
recommenditos-prometheus-1 Up About an hour (healthy)
recommenditos-alertmanager-1 Up About an hour (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796229303.111,"5861"]},{"metric":{"status":"422"},"value":[1796229303.111,"1"]},{"metric":{"status":"413"},"value":[1796229303.111,"1"]}]}}
=== minute check 7
    PID    PPID     SID ELAPSED COMMAND
Wed 02 Dec 2026 04:36:12 PM UTC
- Missing 0, unexpected 0, duplicated 0.
- Exactly one record per successful request: **yes**.

/dev/vda1      20617822208 11877404672 8723640320  58% /
recommenditos-monitor-1 Up 53 minutes
recommenditos-api-1 Up 53 minutes (healthy)
recommenditos-proxy-1 Up About an hour
recommenditos-grafana-1 Up 2 hours (healthy)
recommenditos-prometheus-1 Up 2 hours (healthy)
recommenditos-alertmanager-1 Up 2 hours (healthy)
recommenditos-cadvisor-1 Up 24 hours (healthy)
recommenditos-node-exporter-1 Up 24 hours (healthy)
0 2026-12-02T15:42:59.806924785Z
{"status":"success","data":{"alerts":[]}}
{"status":"success","data":{"resultType":"vector","result":[{"metric":{"status":"200"},"value":[1796229372.312,"6094"]},{"metric":{"status":"422"},"value":[1796229372.312,"1"]},{"metric":{"status":"413"},"value":[1796229372.312,"1"]}]}}
```

### After the run
```text
$ ./deploy.sh status
deploy.sh: the api container runs ghcr.io/mlops-2627q1-mds-upc/mlops_recommenditos/api:<RELEASE> (healthy)
deploy.sh: the stack files are /opt/recommenditos/stacks/47448f5d435d1bf8
deploy.sh: the previous tag is 50d13c9ff1f9435bc37795df075badbb094a7862
running: ed44ebc1c8d16b85cf7fe0350f632000bec282ba
[exit 0]

$ docker inspect -f {{.RestartCount}} {{.State.StartedAt}} recommenditos-api-1
0 2026-12-02T15:42:59.806924785Z
[exit 0]

$ date -u
Wed 02 Dec 2026 04:36:28 PM UTC
[exit 0]

$ ls -l loadtest-final/reports/loadtest/
total 232
-rw-rw-r-- 1 recommenditos recommenditos  3677 Dec  2 17:15 laptop-dry-run-2026-10-22.json
-rw-rw-r-- 1 recommenditos recommenditos 10612 Dec  2 17:15 laptop-dry-run-2026-10-22-locust.json
-rw-rw-r-- 1 recommenditos recommenditos  2443 Dec  2 17:15 laptop-dry-run-2026-10-22.md
-rw-rw-r-- 1 recommenditos recommenditos  3502 Dec  2 17:15 vm-2026-10-31-workers-1.json
-rw-rw-r-- 1 recommenditos recommenditos 32858 Dec  2 17:15 vm-2026-10-31-workers-1-locust.json
-rw-rw-r-- 1 recommenditos recommenditos  2306 Dec  2 17:15 vm-2026-10-31-workers-1.md
-rw-rw-r-- 1 recommenditos recommenditos  3553 Dec  2 17:15 vm-2026-10-31-workers-2.json
-rw-rw-r-- 1 recommenditos recommenditos 33564 Dec  2 17:15 vm-2026-10-31-workers-2-locust.json
-rw-rw-r-- 1 recommenditos recommenditos  2351 Dec  2 17:15 vm-2026-10-31-workers-2.md
-rw-rw-r-- 1 recommenditos recommenditos  2006 Dec  2 17:15 vm-2026-11-05-full-stack.json
-rw-rw-r-- 1 recommenditos recommenditos 34220 Dec  2 17:15 vm-2026-11-05-full-stack-locust.json
-rw-rw-r-- 1 recommenditos recommenditos  1595 Dec  2 17:15 vm-2026-11-05-full-stack.md
-rw-rw-r-- 1 recommenditos recommenditos 35996 Dec  2 17:15 vm-2026-11-05-full-stack-prometheus.json
-rw-rw-r-- 1 recommenditos recommenditos  3459 Dec  2 17:35 vm-2026-12-02-full-stack-workers-1.json
-rw-rw-r-- 1 recommenditos recommenditos 32969 Dec  2 17:35 vm-2026-12-02-full-stack-workers-1-locust.json
-rw-rw-r-- 1 recommenditos recommenditos  2239 Dec  2 17:35 vm-2026-12-02-full-stack-workers-1.md
[exit 0]

$ wc -l loadtest-final.log
61 loadtest-final.log
[exit 0]

=== alerts 2 min after the run
Wed 02 Dec 2026 04:37:40 PM UTC
{"status":"success","data":{"alerts":[]}}
    PID    PPID     SID COMMAND
ls: cannot access '/tmp/loadtest-*': No such file or directory
326M	/opt/recommenditos/.cache/uv
```

### Clean-up
```text
=== clean-up VM
[exit 0]
ls: cannot access 'loadtest-final': No such file or directory
ls: cannot access 'loadtest-final.log': No such file or directory
ls: cannot access 'loadtest-final.pid': No such file or directory
-rwxr-xr-x 1 recommenditos recommenditos 27981 Nov  8 14:37 deploy.sh.pre-ed44ebc
326M	.cache/uv
109M	.local/share/uv
Filesystem       1B-blocks        Used  Available Use% Mounted on
/dev/vda1      20617822208 11823853568 8777191424  58% /
Wed 02 Dec 2026 04:38:08 PM UTC
=== clean-up laptop
$ git -C <LAPTOP_REPO> worktree remove --force /tmp/latency-run-wt
worktree removed [exit 0]
ls: cannot access '/tmp/latency-run-wt': No such file or directory
worktree list entries for latency-run-wt: 0
LAPTOP_REPO status:
main
```
