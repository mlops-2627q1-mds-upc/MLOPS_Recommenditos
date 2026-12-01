Architecture
============

This page shows how the price component is built, in five views:

- the use cases: who uses the system for what;
- the logical view: which components are part of the ML lifecycle, which containers there are and how they talk ([C4](https://c4model.com/) container level);
- the class view: the main classes of the serving code;
- the dynamic view: how a request travels through the stack;
- the physical view: where the containers run.

It then names the architectural patterns, what the design leaves out, and the decisions behind both, with their entries in the [Engineering Decision Notebook][edn] (EDN).
What each part must do is in the [specification](specification.md); how to run the API and the stack is in [The API](api.md) and [Deployment](deployment.md).

Everything drawn is built and on `main`.
A solid arrow is a request or a write; a dashed arrow is a read, a scrape or a check from outside, or a step a person takes (in the use cases, an «include»).

## Use cases

Mermaid has no use-case diagram, so this one is a flowchart drawn as one: the actors stand outside the system boundary, the use cases are the rounded shapes inside it, and a plain line joins an actor to a use case it takes part in.
The boundary is the whole system, so the replay job and the drift job are parts of it, not actors.
The actors are the three kinds of user the rest of the page serves, the sellers and buyers of the public API and the team that runs and changes the system, and two outside services that take part in it, Better Stack and GitHub Actions.

```mermaid
flowchart LR
    subgraph u_left[" "]
        direction TB
        u_seller["<b>Seller</b><br/>«actor», end user"]
        u_buyer["<b>Buyer</b><br/>«actor», end user"]
        u_team["<b>Team member</b><br/>«actor»"]
    end

    subgraph u_system["Recommenditos system"]
        u_uc1(["Value a car<br/>UC1, /v1/predict"])
        u_uc2(["Get a price range<br/>UC2, /v1/price-range"])
        u_comp(["Find comparables<br/>UC2, /v1/comparables"])
        u_replay(["Replay listings<br/>NFR-11"])
        u_watch(["Watch the service<br/>NFR-05, FR-14"])
        u_retrain(["Retrain and promote a model<br/>FR-15"])
        u_gate(["Pass the promotion gate<br/>NFR-01"])
        u_deploy(["Deploy or roll back an image<br/>NFR-13"])
    end

    subgraph u_right[" "]
        direction TB
        u_better["<b>Better Stack</b><br/>«actor», «system»"]
        u_gha["<b>GitHub Actions</b><br/>«actor», «system»"]
    end

    u_seller --- u_uc1
    u_buyer --- u_uc2
    u_buyer --- u_comp
    u_team --- u_replay
    u_team --- u_watch
    u_team --- u_retrain
    u_team --- u_deploy
    u_retrain -.->|"«include»"| u_gate
    u_watch --- u_better
    u_retrain --- u_gha
    u_gate --- u_gha
    u_deploy --- u_gha
    u_gate ~~~ u_better

    classDef bare fill:none,stroke:none
    class u_left,u_right bare
```

- **End users.** A seller values a car they own (UC1); a buyer asks what a car with the fields they care about costs and which listings are like it (UC2); both reach the API only through nginx.
- **The team.** A person starts the Retrain workflow by hand; GitHub Actions reproduces the pipeline on a GitHub-hosted runner, and the person opens and merges the promotion pull request (FR-15, [EDN-12][edn], [EDN-92][edn]).
  The promotion gate is a required check that GitHub Actions runs on that pull request, and it has to pass before the merge.
  Every merge to `main` that changes more than `docs/`, `reports/` and the Markdown files at the top level is deployed by CD, which runs on GitHub Actions and puts the previous tag back when the new one fails its smoke check (NFR-13).
- **Replay and watching.** There are no real users who report the price a car sold at, so the team starts the replay job by hand: it sends training listings and held-out `ES` listings through nginx as valuations (`/v1/predict` and `/v1/price-range`) and their observed prices as feedback (NFR-11).
  `/v1/feedback` is called from inside the Compose network by the replay job and by the integration suite.
  Watching the service has three parts: Better Stack checks `/health` from outside, the team reads Grafana and the alerts in Discord, and the drift job, which Compose starts and which loops every 15 minutes, reports drift, error and interval coverage per window (FR-14).

## Logical view

### ML and non-ML components

An ML component trains, evaluates, holds, serves or monitors the model, or holds the data the API answers from, and is drawn with a blue fill; the others would look the same in any web service with a database.
The two boxes are the two halves of the ML lifecycle loop: data to the training pipeline, the pipeline to a model bundle and a comparables index, the verdict through the promotion gate and the merge into serving, every answer into the prediction log, the observed prices back as feedback, and drift back to a person who retrains.

```mermaid
flowchart TB
    subgraph l_serve["Serving and monitoring"]
        direction LR
        l_client["<b>HTTP client</b>"]
        l_replay["<b>Replay job</b>"]
        l_api["<b>Price API</b><br/>[FastAPI] contract,<br/>validation, errors"]
        l_served["<b>Served model</b><br/>[ServedModel] price,<br/>explanation, range"]
        l_log[("<b>Prediction log, feedback</b><br/>[SQLite]")]
        l_drift["<b>Drift job</b><br/>[Alibi Detect]"]
        l_client -->|"HTTP, via nginx"| l_api
        l_replay -->|"valuations via nginx,<br/>feedback"| l_api
        l_api -->|"scores with"| l_served
        l_api -->|"one row per answer"| l_log
        l_log -.->|"read, joined<br/>by request ID"| l_drift
    end

    subgraph l_train["Training and promotion"]
        direction TB
        l_pipe["<b>Training pipeline</b><br/>[dvc repro] on the<br/>DVC-tracked listings"]
        l_mlflow[("<b>Experiment tracking</b><br/>[MLflow on DagsHub]")]
        l_bundle[("<b>Model bundle</b><br/>models/lgbm-basic,<br/>pinned by dvc.lock")]
        l_index[("<b>Comparables index</b><br/>[ComparablesIndex] listings,<br/>pinned by dvc.lock")]
        l_ref[("<b>Drift reference</b><br/>10,000 training listings,<br/>pinned by dvc.lock")]
        l_gate{"<b>Promotion gate</b><br/>required CI check"}
        l_pipe -->|"params, metrics"| l_mlflow
        l_pipe -->|"writes"| l_bundle
        l_pipe -->|"builds"| l_index
        l_pipe -->|"samples"| l_ref
        l_pipe -->|"evaluate: metrics.json, dvc.lock"| l_gate
    end

    l_train -->|"merge to main, CD bakes the bundle and index into the API image,<br/>the drift reference into the monitoring image"| l_serve
    l_serve -.->|"drift alert: a person starts the Retrain workflow"| l_train
    l_ref -.->|"compared with each window"| l_drift

    classDef ml fill:#e3eefa,stroke:#2a6db0,color:#0b2e4f
    class l_pipe,l_mlflow,l_bundle,l_index,l_ref,l_gate,l_served,l_drift ml
```

- **Model registry.** There is none at run time ([EDN-08][edn]): `dvc.lock` on `main` pins the bundle the image is built with, so merging a pull request that changes it promotes a model, and `/health` reports the bundle's `dvc.lock` hash (FR-12).
- **Comparables index.** The pipeline builds it (stage `comparables`) and pins it in `dvc.lock` beside the bundle, so it counts as an ML component.
  `/v1/comparables` returns its listings of the same make and model within an age and mileage window, closest first (FR-09).
- **Lineage.** `dvc.lock` ties the bundle to the data and code that produced it, and each model variant has one MLflow run across the pipeline's stages ([EDN-55][edn]).
- **Retraining trigger.** The drift job flags drift and an alert reaches the team's Discord; a person decides to retrain and starts the Retrain workflow (`.github/workflows/retrain.yml`) by hand, which runs `dvc repro` on a GitHub-hosted runner, logs to MLflow and pushes `dvc.lock` to a branch; the person opens the pull request from its link, and the gate decides whether it may merge ([EDN-12][edn], [EDN-92][edn]).
- **Inside the API.** Only `ServedModel`, the `LightGBMModel` it holds and the `ComparablesIndex` are ML; the routes, the validation, the error handling, the metrics and the prediction log are ordinary service code, which is why a model can be replaced without changing them.

### Runtime containers

The system has two halves that meet only in the images CD builds: the containers that answer requests, and the pipeline and checks that build and deliver those images.

```mermaid
flowchart TB
    client["<b>HTTP client</b><br/>front end, script, browser"]
    uptime["<b>Better Stack</b><br/>external check"]
    team["<b>Team member</b><br/>SSH tunnel"]
    discord["<b>Discord</b><br/>team channel"]

    subgraph stack["Docker Compose stack"]
        proxy["<b>Gateway</b> [nginx]<br/>only port reachable from outside<br/>403 for /feedback, /metrics"]
        replay["<b>Replay job</b><br/>profile, started by hand"]
        api["<b>Price API</b><br/>[FastAPI, uvicorn workers]"]
        monitor["<b>Drift job</b> (monitor)<br/>[Alibi Detect, every 15 min]"]
        prom["<b>Prometheus</b>"]
        cadvisor["<b>cAdvisor</b>"]
        nodeexp["<b>node-exporter</b>"]
        alertm["<b>Alertmanager</b>"]
        grafana["<b>Grafana</b><br/>127.0.0.1 only"]
        bundle[("<b>Model bundle</b><br/>in the image")]
        comparables[("<b>Comparables index</b><br/>in the image")]
        log[("<b>Prediction log, feedback</b><br/>SQLite, WAL, volume")]
    end

    monitor -.->|"reads, joins"| log
    monitor -->|"latest window, textfile"| nodeexp
    client -->|"HTTP"| proxy
    uptime -.->|"/health"| proxy
    proxy -->|"other paths"| api
    replay -->|"/v1/predict, /v1/price-range"| proxy
    replay -->|"/v1/feedback"| api
    prom -.->|"scrapes /metrics"| api
    prom -.->|"scrapes"| cadvisor
    prom -.->|"scrapes"| nodeexp
    prom -->|"firing alerts"| alertm
    alertm -->|"webhook"| discord
    grafana -.->|"queries"| prom
    team -.->|"tunnel"| grafana
    api -.->|"loads at start"| bundle
    api -.->|"looks up"| comparables
    api -->|"writes"| log
```

### Build and delivery

```mermaid
flowchart TB
    b_dagshub[("<b>DagsHub</b><br/>DVC remote, MLflow")]
    b_dvc["<b>DVC pipeline</b><br/>[dvc repro]"]
    b_ci["<b>CI</b> [GitHub Actions]<br/>tests, Serving runtime,<br/>Promotion gate, Integration"]
    b_laptop["<b>Team laptop</b><br/>docker build,<br/>docker save"]
    b_cd["<b>CD</b> [GitHub Actions]<br/>build, push, deploy"]
    b_image[("<b>Release images</b> [GHCR]<br/>API (runtime, bundle, index),<br/>stack files, monitoring")]
    b_vm["<b>FIB Virtech VM</b><br/>deploy.sh"]

    b_dvc <-->|"data, models, runs"| b_dagshub
    b_dvc -->|"dvc.lock, metrics.json<br/>in a pull request"| b_ci
    b_ci -->|"merge to main"| b_cd
    b_dvc -->|"dvc pull: bundle, index,<br/>monitoring samples"| b_laptop
    b_laptop -.->|"fallback: docker save, ssh,<br/>docker load of all three images"| b_vm
    b_cd -->|"dvc pull, build, push"| b_image
    b_image -->|"deploy.sh pulls all three"| b_vm
```

| Container | Responsibility | Code |
|-----------|----------------|-------------|
| **Gateway** (nginx 1.30, unprivileged) | The only service whose port is reachable from outside the host; answers `/feedback` and `/metrics` with 403; sets security headers; its own 403, 413 and 503 are RFC 9457 problems without an `instance` (the request ID is in the `X-Request-ID` header), and a browser that accepts `text/html` gets an HTML page for the 503 | `deploy/nginx.conf` |
| **Price API** (FastAPI, uvicorn; `WEB_CONCURRENCY` workers) | Validates and prices a request and explains the price (FR-08); `/v1/predict`, `/v1/price-range`, `/v1/comparables`, `/v1/makes`, `/v1/feedback`, `/health`, `/metrics`, `/docs`; at `/` the web page, plain files in the image ([EDN-96][edn]) | `recommenditos/api/` |
| **Model bundle** (directory in the image) | UC1 and UC2 boosters, interval offsets, feature pipeline; `/health` reports its `dvc.lock` hash (FR-12) | `Dockerfile`, `modeling/model.py` |
| **Comparables index** (`data/processed/comparables.parquet`, copied into the image) | The training and validation listings `/v1/comparables` searches (FR-09) | `recommenditos/data/build_comparables.py` (stage `comparables`), `recommenditos/api/comparables.py` |
| **Prediction log and feedback** (SQLite in WAL mode, named volume) | One row per answer (FR-13) and per observed price (FR-10), joined by request ID (FR-14) | `api/prediction_log.py` |
| **Replay job** (service `replay`, Compose profile) | Started by hand: sends control listings and the `ES` holdout as `/v1/predict` and `/v1/price-range` requests through nginx, and each observed price to `/v1/feedback` at `api:8000` (NFR-11, EDN-100) | `monitoring/`, [Replay](monitoring.md#replay) |
| **Drift job** (service `monitor`, Alibi Detect, loop container) | Every 15 minutes, input drift per window of logged requests against the drift reference (10,000 training listings, stage `monitoring_samples`, baked into the monitoring image), then error and interval coverage from the window's feedback (FR-14, EDN-14, EDN-101); stores the results in `monitor.db` and hands the latest to node-exporter's textfile collector | `monitoring/`, [Drift job](monitoring.md#drift-job) |
| **Prometheus, cAdvisor, node-exporter** | Prometheus scrapes the API's `/metrics`, cAdvisor (per container), node-exporter (the host), Alertmanager, Grafana and itself inside the network every 15 s and keeps at most 2 GB or 60 days; no published port (NFR-04, EDN-99) | `deploy/compose.yaml`, `deploy/prometheus/`, [Monitoring](monitoring.md#resource-monitoring) |
| **Alertmanager** | Takes the alerts that Prometheus' tested rules fire and posts them to the team's Discord, each with what to do (#225, EDN-99); Grafana's own alerting is off; no published port | `deploy/alertmanager/`, [Alerts](monitoring.md#alerts) |
| **Grafana** | Two provisioned dashboards, Service health and Model performance; its port is published on the host's `127.0.0.1` only and reached through an SSH tunnel | `deploy/grafana/`, [Grafana](monitoring.md#grafana) |
| **Better Stack** (formerly Better Uptime) | Checks `/health` from outside every 3 minutes and emails on an outage; its status page and availability figure feed the report (NFR-05, [External uptime check](deployment.md#external-uptime-check)) | `tools/uptime_monitor.py` |
| **DVC pipeline** | Turns the raw listings into the model bundle, its metrics and the gate's verdict | `dvc.yaml`, [pipeline](pipeline.md) |
| **DagsHub** | DVC remote for data and models; hosted MLflow for every run | [data versioning](data-versioning.md) |
| **CI** (GitHub Actions) | On every pull request: lint, tests on Linux and Windows, Serving runtime, Promotion gate, integration tests through nginx | `.github/workflows/ci.yml` |
| **CD** (GitHub Actions, GHCR) | On a merge to `main` that changes more than `docs/`, `reports/` and the Markdown files at the top level (a merge that touches only those is not built or deployed), `cd.yml` builds and pushes three images, the API image, the stack image, which carries the commit's stack files, and the monitoring image of the replay and the drift job; `deploy.yml` then deploys them to the VM, runs the smoke check and puts the previous release back if it fails (NFR-13) | `.github/workflows/cd.yml` and `deploy.yml`; deploying to the VM has been on since 2026-10-30 ([Deployment](deployment.md#turn-continuous-deployment-on)) |

The API calls no other service at request time: no DagsHub, no MLflow.
The state it keeps outside the image is the prediction log on its volume and the workers' metric files in a tmpfs, so a worker or the whole container can be restarted or replaced without losing a request's context.

## Class view: the serving code

The main classes of `recommenditos/api/` and the model they load from `recommenditos/modeling/`, with the members the routes use; the ML classes have the blue fill of the logical view.
`FeatureSpace` is defined in `recommenditos/data/build_features.py`, the one class here outside `api/` and `modeling/`.
The routes are functions, not classes, so they are drawn as one box: FastAPI hands each of them but `makes` the objects the app holds through `Depends` (`api/dependencies.py`); `makes` reads the answer that startup stored in `app.state.makes`.

```mermaid
classDiagram
    direction TB
    class Routes["v1 routes"] {
        <<api/routes>>
        predict(listing) Valuation
        price_range(car) PriceRange
        comparables(car) Comparables
        makes() Makes
        feedback(body) FeedbackReceipt
    }
    class ServedModel {
        model: LightGBMModel
        info: ModelInfo
        load(directory)$
        faults(body)
        value(request) Estimate
        price_range(request)
    }
    class ModelInfo {
        variant
        version
        trained_at
    }
    class ComparablesIndex {
        listings: DataFrame
        load(path)$
        search(query, k)
    }
    class ApiMetrics {
        observe_request(...)
        observe_valuation(...)
        exposition()
    }
    class PredictionLog {
        record(request, answer)
    }
    class PredictionStore {
        <<interface>>
        record_answer(AnswerRecord)
        record_feedback(Feedback)
        close()
    }
    class SqliteStore {
        path
        max_bytes
        prune() int
    }
    class Model {
        metadata
        predict_eur(frame) Series
        predict_interval_eur(frame)
    }
    class LightGBMModel {
        booster
        intervals
        log_price_contributions(frame)
    }
    class FeatureSpace {
        schema
        load(directory, name)$
    }

    Routes ..> ServedModel : Depends
    Routes ..> ComparablesIndex : Depends
    Routes ..> ApiMetrics : Depends
    Routes ..> PredictionLog : one per request
    Routes ..> PredictionStore : feedback
    ServedModel *-- LightGBMModel
    ServedModel *-- ModelInfo
    LightGBMModel --|> Model
    Model o-- FeatureSpace : space
    PredictionLog --> PredictionStore
    PredictionStore <|.. SqliteStore

    style ServedModel fill:#e3eefa,stroke:#2a6db0,color:#0b2e4f
    style LightGBMModel fill:#e3eefa,stroke:#2a6db0,color:#0b2e4f
    style Model fill:#e3eefa,stroke:#2a6db0,color:#0b2e4f
    style FeatureSpace fill:#e3eefa,stroke:#2a6db0,color:#0b2e4f
    style Routes fill:#ffffff,stroke:#333333,color:#000000
    style ComparablesIndex fill:#e3eefa,stroke:#2a6db0,color:#0b2e4f
    style ApiMetrics fill:#ffffff,stroke:#333333,color:#000000
    style PredictionLog fill:#ffffff,stroke:#333333,color:#000000
    style PredictionStore fill:#ffffff,stroke:#333333,color:#000000
    style SqliteStore fill:#ffffff,stroke:#333333,color:#000000
    style ModelInfo fill:#ffffff,stroke:#333333,color:#000000
```

- **`create_app`** (`api/app.py`) builds the app once per uvicorn worker: it loads the bundle with `ServedModel.load` and the comparables index, keeps them and the `ApiMetrics` in `app.state`, and its lifespan opens one `SqliteStore` per run of the app and closes it at shutdown.
  A bundle that cannot be served, or a log that cannot be opened, fails the startup instead of the first request.
- **`ServedModel`** (`api/serving.py`) is the boundary between the service and the model.
  It calls `load_model` (`modeling/model.py`), which reads `model.json`, loads the `FeatureSpace` the model was trained on, and returns the `Model` subclass the bundle names; `ServedModel` accepts only a `LightGBMModel`, because only its boosters give the SHAP values of FR-08.
  It scores every request of a worker on one thread, in arrival order (issue #179).
- **`PredictionStore`** is the store interface: routes write through `PredictionLog`, which records one answer per request, and `/v1/feedback` calls `record_feedback`; `SqliteStore` is the only implementation ([EDN-86][edn]).
- **`ApiMetrics`** (`api/metrics.py`) holds the Prometheus metrics that `/metrics` exposes (FR-11); `MetricsMiddleware` times every request with it.
- **Left out:** `Settings` (`api/settings.py`, read once by `create_app`), the Pydantic schemas under `api/schemas/` other than `ModelInfo`, the three middleware classes besides `MetricsMiddleware` (`RequestIdMiddleware`, `UnexpectedErrorMiddleware`, `BodySizeLimitMiddleware`; the dynamic view below shows the request ID and the size limit), and the `MedianBaselineModel` and `RidgeModel` subclasses of `Model`, which the pipeline trains as baselines and the API refuses.

## Dynamic view: a request through the stack

### Pricing a listing

`POST /v1/predict` is the main path: it shows which component refuses a bad request, where the model runs, and why a client never gets an answer the prediction log does not hold (NFR-03).
`/v1/price-range` and `/v1/comparables` follow the same path with their own route and `ServedModel.price_range` or `ComparablesIndex.search`.

```mermaid
sequenceDiagram
    autonumber
    actor client as HTTP client
    box Compose network on the VM
        participant proxy as nginx
        participant api as API<br/>routes/predict.py
        participant served as ServedModel
        participant model as LightGBMModel
        participant log as PredictionLog,<br/>SqliteStore
    end

    client->>proxy: POST /v1/predict
    proxy->>api: to api:8000
    Note over api: request ID, 10 KB limit (413),<br/>ValuationRequest (422)
    api->>served: faults(listing)
    served-->>api: faults (may be empty)
    Note over api: any fault: 422
    api->>served: value(listing)
    served->>model: predict_eur,<br/>log_price_contributions
    model-->>served: price, SHAP values
    served-->>api: Estimate
    api->>log: record(listing, valuation)
    alt the log cannot write
        log-->>api: StoreError
        api-->>proxy: 503 problem
    else the row is written
        log-->>api: done
        api-->>proxy: 200 Valuation
    end
    proxy-->>client: the API's answer
```

Every error the API sends on this path is an RFC 9457 problem whose `instance` names the request ID ([EDN-84][edn]).
While the API is down, nginx answers 503 itself: a problem without `instance`, whose request ID is only in the `X-Request-ID` header, or, for a browser that accepts `text/html`, a page that retries by itself.

### Storing an observed price

`POST /v1/feedback` stores the price a listing was observed at against the answer's request ID, the delayed label FR-14 needs to compute the real error.
nginx refuses it from outside, so it is called only from inside the Compose network and with the API key as a second layer ([EDN-13][edn]).

```mermaid
sequenceDiagram
    autonumber
    actor outsider as Client outside the VM
    box Compose network on the VM
        participant proxy as nginx
        participant replay as Replay job
        participant api as API<br/>routes/feedback.py
        participant store as SqliteStore
    end

    outsider->>proxy: POST /v1/feedback
    proxy-->>outsider: 403 problem
    replay->>api: POST /v1/feedback to api:8000,<br/>X-API-Key, request ID, price
    Note over api: no or a wrong key: 401
    api->>store: record_feedback(Feedback)
    store-->>api: FeedbackResult
    api-->>replay: 201 stored, 200 same price again,<br/>404 unknown request, 409 conflict,<br/>503 log unavailable
    Note over store: the drift job reads the same<br/>join as the view labelled_predictions
```

A 409 means that another price is stored for the answer, or that the answer gave no price, as one of `/v1/comparables` does.
The replay job is such a sibling container, the Compose service `replay` ([Replay](monitoring.md#replay)); `tests/integration/test_deployed_feedback.py` calls the endpoint the same way, with the key, and reads the joined row from the log.

## Physical view: deployment

```mermaid
flowchart TB
    d_user["<b>Client</b>"]
    d_uptime["<b>Better Stack</b>"]
    d_nat["<b>University NAT</b><br/>nattech.fib.upc.edu:40520"]
    d_laptop["<b>Team laptop</b>"]
    d_ghcr[("<b>GHCR</b>")]
    d_discord["<b>Discord</b>"]

    subgraph d_vm["FIB Virtech VM"]
        direction LR
        d_proxyc["<b>proxy</b><br/>nginx-unprivileged:1.30<br/>listens on 8080"]
        d_apic["<b>api</b><br/>API_IMAGE:sha<br/>user 10001, port 8000"]
        d_replayc["<b>replay</b><br/>profile, started by hand"]
        d_monc["<b>monitor</b><br/>MONITORING_IMAGE:sha"]
        d_prom["<b>prometheus, cadvisor,<br/>node-exporter, alertmanager</b><br/>no published port"]
        d_graf["<b>grafana</b><br/>127.0.0.1:3000"]
        d_tmpfs[("<b>tmpfs</b><br/>/tmp, /tmp/prometheus")]
        d_vol[("<b>volume</b> prediction-log<br/>/var/lib/recommenditos")]
    end

    d_user -->|"HTTP, port 40520"| d_nat
    d_uptime -.->|"/health"| d_nat
    d_nat -->|"host port 8080"| d_proxyc
    d_laptop -.->|"SSH tunnel<br/>to Grafana"| d_vm
    d_laptop -.->|"fallback: docker save, ssh, docker load<br/>of the release's three images"| d_vm
    d_ghcr -->|"deploy.sh pulls the release's<br/>three images"| d_vm
    d_proxyc -->|"api:8000"| d_apic
    d_replayc -->|"valuations"| d_proxyc
    d_replayc -->|"feedback"| d_apic
    d_prom -.->|"scrapes<br/>/metrics"| d_apic
    d_graf -.->|"queries"| d_prom
    d_prom -->|"webhook"| d_discord
    d_apic --- d_tmpfs
    d_apic --- d_vol
    d_monc -.->|"reads"| d_vol
    d_monc -->|"textfile volume"| d_prom
```

- **The VM.** One FIB Virtech VM for the semester ([EDN-17][edn]); its size, operating system and reachable ports were verified on 2026-10-30 ([The VM](deployment.md#the-vm)).
  The 4 GB of RAM and 20 GB of disk are what the course announced and what NFR-04 budgets for.
  Clients use `http://nattech.fib.upc.edu:40520`, which the university's NAT forwards to the VM's port 8080.
- **The stack.** Docker Compose runs the project `recommenditos` from `/opt/recommenditos` with eight long-running services: `proxy`, `api`, `monitor`, `prometheus`, `cadvisor`, `node-exporter`, `alertmanager` and `grafana` ([EDN-87][edn], [EDN-99][edn], [EDN-101][edn]).
  A ninth, `replay`, sits behind a Compose profile, so `up` and every deploy leave it alone ([EDN-100][edn]).
  `proxy` is the only service whose port is reachable from outside the host; `grafana` publishes one on the host's `127.0.0.1`, which only an SSH tunnel reaches, and the others publish none, so `api` is reachable only inside the Compose network.
  The host port is `HTTP_PORT` in the stack's `.env`: 8080 on the VM and on a laptop, where `make stack` runs the same stack.
  Every long-running service restarts after a crash and after a reboot, and `proxy` and `monitor` start once the API's health check passes (NFR-05).
- **Storage.** The workers' metric files live in a tmpfs, the temporary files of SQLite and Python in another one on `/tmp`, and the prediction log on the named volume `prediction-log`, which survives a new image and which `monitor` mounts too; all are owned by the service user.
  Prometheus, Alertmanager, Grafana and `monitor` keep their data in named volumes of their own.
  Everything else in the API container is the image, mounted read-only ([Deployment](deployment.md#the-stack)).
- **How the image gets there.** CD builds the API image in GitHub Actions and pushes it to GHCR with a stack image and a monitoring image of the same tag; the stack image holds the commit's `compose.yaml`, `nginx.conf` and configuration folders, and `deploy/deploy.sh` on the VM pulls all three and starts them, so the VM needs neither the repository, DVC nor a DagsHub token, and its stack files never drift from the release ([Deployment](deployment.md#the-stack-files-on-the-vm)).
  The Deploy workflow's jobs on the VM run on a self-hosted runner there, which may run nothing but `deploy.sh` and hands it the job's token for the private package; the smoke check runs from outside ([EDN-94][edn]).
  Rolling back is starting the previous tag with its stack files, which `deploy.sh` does on its own when a new tag does not come up healthy; when GHCR cannot be reached, a laptop can build the three images and stream them with `docker save | ssh docker load`, and `deploy.sh` then finds all three on the VM and pulls none of them ([Fallback without GHCR](deployment.md#every-deploy)).

## Patterns

| Pattern | Where | Why | Decision |
|---------|-------|-----|----------|
| Model as a service behind a stateless API | Price API | Clients depend on the HTTP contract only, so a model can be swapped by a merge without changing them, and any worker can answer any request | FR-12, [EDN-08][edn] |
| Model baked into the image at build time | `Dockerfile` copies `models/lgbm-basic` | The image that was tested is the one that runs, startup needs no network, and a rollback is the previous tag | [EDN-08][edn] |
| Reverse proxy as gateway | nginx in front of the API | One port reachable from outside the host; nginx refuses `/feedback` and `/metrics` at the edge, so only services inside the Compose network reach them | FR-10, [EDN-13][edn], [EDN-87][edn] |
| Prediction log with a delayed-label feedback loop | `api` writes the log; `replay` and `monitor` use it | Prices are observed after the answer, so the real error and the interval coverage can only be computed by joining the observed price to the logged answer by request ID | FR-13, FR-10, FR-14, [EDN-100][edn], [EDN-101][edn] |
| Repository (store interface) | `PredictionStore` protocol (`record_answer`, `record_feedback`, `close`), implemented by `SqliteStore` | The API writes through these three methods only, so moving to PostgreSQL is a new class, not a change in the routes; the drift job reads the tables with SQL | [EDN-86][edn] |
| One endpoint per use case | `/v1/predict` (UC1), `/v1/price-range` (UC2) | The two use cases require different fields and return different answers, so each gets its own schema, validation and documentation | [EDN-15][edn] |
| Versioned client contract | `/v1` routers; `/`, `/health`, `/metrics` at the root | An incompatible change can ship as `/v2` beside `/v1`; monitors and Prometheus find the operational endpoints where they look for them | - |
| Training-only libraries kept out of serving | `[project] dependencies` against dependency groups | MLflow, `shap` and MAPIE stay out of the image, which keeps it under NFR-04's 1 GB (723 MB in CD's size check on 2026-11-17, [run 44116799200](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/actions/runs/44116799200)); `make test-serving` fails on a serving import from a group | [EDN-47][edn], [EDN-11][edn], [EDN-85][edn] |
| Promotion as a gated merge | Required CI check `Promotion gate` | A pull request that changes `dvc.lock` fails unless its committed verdict passes NFR-01's gate, so promoting a model is a reviewed merge; the SC-04 waiver for `lgbm-basic` is versioned in `params.yaml` | [EDN-12][edn], [EDN-62][edn], [EDN-06][edn] |
| Health-checked containers with a restart policy | Image `HEALTHCHECK`, `restart: unless-stopped` | A crashed or hung API is back within NFR-05's 30 s, and nginx answers 503 meanwhile; for a hang, the healthcheck kills the server behind Docker's init (`init: true`) | [EDN-10][edn], [EDN-93][edn] |
| Pull-based monitoring, alerts as code | Prometheus, Alertmanager and Grafana in every stack | Prometheus pulls the metrics, so no service has to know the monitor; its rules, their tests and the dashboards are files in `deploy/` that travel with each release, and an alert says what to do | [EDN-99][edn] |

## What the design leaves out

Each of these would add a moving part that no requirement needs yet:

- **A container orchestrator.** The system runs on one VM ([EDN-17][edn]), where Docker Compose restarts and connects the containers ([EDN-87][edn]).
- **A model registry at run time.** The API never asks MLflow for a model; startup would then depend on DagsHub being reachable ([EDN-08][edn]).
- **A database server.** One SQLite file serves the workers and the drift job on one host; PostgreSQL would cost a container, a secret and memory on the 4 GB VM ([EDN-86][edn]).
- **TLS and an automatic-TLS proxy.** Every publicly reachable endpoint is read-only and carries no secret, so NFR-09 needs no TLS, and Caddy's or Traefik's automatic certificates would bring nothing nginx lacks ([EDN-13][edn], [EDN-87][edn]).

## Decisions

The entries in the [EDN][edn] that shape this architecture:

| EDN | Decision |
|-----|----------|
| EDN-06 | A model is deployable only when it meets the success criteria |
| EDN-08 | The model is baked into the API image; promoting a model is a merge to `main` |
| EDN-10 | The availability target is recovery within 30 seconds |
| EDN-11 | Serving explains predictions without the `shap` package |
| EDN-12 | Retraining and promotion are started by a person, and a failing gate blocks the merge |
| EDN-13 | The feedback endpoint is reachable only inside the Compose network |
| EDN-14 | Drift is tested on windows of 1,000 requests at level 0.005 |
| EDN-15 | `/predict` requires ten fields; UC2 has its own endpoint (absorbs EDN-16) |
| EDN-17 | The component is deployed on the FIB Virtech VM |
| EDN-28 | The pipeline code is one module per DVC stage |
| EDN-47 | The serving runtime is separated by dependency groups |
| EDN-55 | Each model variant has one MLflow run across stages |
| EDN-62 | `lgbm-basic` is the candidate model, with the gate's SC-04 waiver |
| EDN-84 | Every API error is an RFC 9457 Problem Details object |
| EDN-85 | Serving adds MAPIE's offsets itself |
| EDN-86 | The prediction log and the feedback are one SQLite file in WAL mode |
| EDN-87 | The API runs on the VM as a Compose stack behind nginx from Milestone 4 |
| EDN-88 | The `/predict` p95 target is 250 ms on the one-vCPU VM, served by one worker |
| EDN-91 | A green CI run on `main` publishes the API image to GHCR |
| EDN-92 | A manually started GitHub Actions workflow retrains and prepares the promotion pull request |
| EDN-93 | A hung API is ended by its healthcheck and restarted by Docker |
| EDN-94 | CD deploys releases through a VM runner that may only run `deploy.sh` |
| EDN-95 | CI fails on fixable image vulnerabilities, and the containers run locked down |
| EDN-96 | The web page ships in the API image as plain files, without a framework |
| EDN-99 | Prometheus and two exporters in every stack, Grafana through SSH, alerts to Discord |
| EDN-100 | Control and `ES` holdout listings are replayed by hand from a Compose profile |
| EDN-101 | A loop container tests each window for drift and keeps the results in SQLite |
| EDN-104 | The containers log to the VM's journal, so their logs survive a deploy |

[edn]: https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md
