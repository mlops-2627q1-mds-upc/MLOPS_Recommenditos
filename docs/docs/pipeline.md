The DVC pipeline
================

How the pipeline is laid out, what each stage promises the next one, and how to work on a stage without colliding with anyone else.
For the DVC remote, tracking granularity and the day-to-day `dvc pull` / `dvc push` rules, see [Data versioning](data-versioning.md).

Running it
----------

```bash
uv sync
uv run dvc repro          # or: make repro
uv run dvc metrics show   # or: make metrics
```

`download.source` in `params.yaml` is `zenodo`, so `dvc repro` builds the pipeline from the real snapshot: the `download` stage fetches the pinned Zenodo file itself, checks it against `download.md5` and converts it to Parquet.
The committed `dvc.lock` records that run, and `dvc pull` gets every artefact it names, so a clean clone has the whole pipeline up to date without running a stage.
Setting the parameter back to `synthetic` swaps in a generated stand-in, which needs neither the network nor DagsHub access; that is what the test suite uses and what a contributor without credentials can still run.

Because the source is a parameter, `dvc.lock` records which one every artefact was built from, so a run on synthetic data cannot pass unnoticed: `dvc status` reports a workspace whose `download.source` disagrees with the lock.
`dvc params diff` does not show this, because it compares the params files of two Git revisions rather than the lock against the workspace.
`metrics.json` carries the resolved value as its `data_source` leaf, so a number read off `dvc metrics show` says which data it was measured on and no stand-in result can be quoted as a model result.

What `download.source: zenodo` costs, measured on the real file: about 1 GB of RAM (peak RSS 929 MB, because the frame is read and validated whole) and about 1 GB of disk, being the 548 MB CSV cached in `data/external/`, the 215 MB Parquet and another 215 MB for its copy in the DVC cache.
The stage takes about 90 s with a cold cache and about 66 s with a warm one, because the CSV is downloaded once and reused from there, so a rerun costs a 25-second re-read rather than a download (see [Data versioning](data-versioning.md)).
A clean clone pays none of that, because `dvc pull` brings the Parquet down and the stage is already up to date.
CI never runs the stage; the test suite covers it against fixtures instead.

That is measured, not assumed, and it is the drill NFR-06 names.
The record below is the dry run before the first delivery's cut, on 2026-10-12; the drill is repeated on the delivery commit, and this record is then replaced by that run.
It ran in a fresh `git clone` of commit `804ea06` (#111) on Linux, with a cache of its own, the DVC credentials in `.dvc/config.local` and no `.env`, so with tracking off and no run written to the MLflow server.
`dvc pull` fetched 76 files and added 72 in 258 s, plain `dvc status` reported the pipeline up to date, and `dvc repro` then reported all thirteen stages as `didn't change, skipping` and finished with `Data and pipelines are up to date.` in 3 s.
Nothing came from Zenodo: the clone had no `data/external/` directory at all, its `metrics.json` and `data/raw/listings.parquet` were byte-identical to the ones this repository produced, and `git status` was clean afterwards.
The run before it, on `3e05487` (#66, 2026-10-01), fetched 34 files, added 32 and skipped twelve stages; the validation stages' outputs and the `compare-energy` stage have been added since.

That part executes no stage, so on its own it shows that the committed lock, the code and the remote agree, not that the stages reproduce their outputs.
So the dry run went on to `dvc repro --force` in the same clone, which ran all thirteen stages, from the Zenodo download on, in 277 s on a four-core laptop under load from other work.

- **Reproduced byte for byte**, by the MD5 the committed lock records: the raw and the interim Parquet, the five split files and `supported_makes.json`, both feature matrices, the validation summary, the fitted estimator of every variant (`lookup.parquet`, `pipeline.joblib` and both `booster.txt`) and `metrics.json`.
  The splits and every metric are therefore the same, without needing the ±0.1 percentage points NFR-06 allows.
- **Different, because it records the run and not its result:** `model.json` (`trained_at`, the fit times, and the tracking fields, which are empty with tracking off), the `mlflow_run_id` line of each `reports/metrics/<variant>.json`, which is the only line of those files that changed, and the emissions files and the energy comparison, which are measurements.
- **Different, because Great Expectations stamped them:** the Great Expectations context, which gets fresh ids on every build (see [Data validation](#data-validation)), and the validation results and the Data Docs, which then carried the run's time and random ids; `summary.json`, the file the report quotes, had the same hash.
  Since [#289](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/289) a rerun of `validate-data` on the same data and the same context writes the same bytes, so on a forced run the results and the Data Docs now differ only because the context they were run against does.
- **Not covered:** MLflow tracking, which a tracked `dvc repro` of record exercises and `reports/analysis/run_provenance_check.py` checks against the server, and any operating system other than Linux.

Nothing of the forced run was pushed or committed, and the clone was removed afterwards.

The same forced run on a GitHub-hosted runner (AMD EPYC 7763, 4 vCPU) on 2026-10-22 ([#201](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/201#issuecomment-6347639135)) reproduced every data file and every fitted estimator above byte for byte except one, the Ridge baseline's `pipeline.joblib`, and so `metrics.json` (`variants.b1.mdape`) and `reports/metrics/b1.json` (191 of its 580 leaves) differ as a result.
`b1`'s MdAPE moved by 0.0007 percentage points, while 17 of its per-segment and masked-input shares moved by more than 0.1 point, the largest by 0.95 points on the 105 test rows of Hyundai; no gate verdict changed, and two runs on the runner agreed with each other.
So NFR-06 holds across machines for the splits, the models that are served and the headline metrics, and not for every per-segment figure of `b1`; the model card says what is promised across CPU architectures.

The tests never run the pipeline through DVC.
They call the same stage functions in the same order against a synthetic fixture in a temporary directory, so `pytest` stays fast and hermetic:

```bash
make test
```

The model tests check behaviour as well as the contract and the gate.
`tests/test_model_behaviour.py` holds the behavioural tests of the trained models, one test class per type:

| Type | What has to hold | Variants |
|------|------------------|----------|
| Minimum functionality (MFT) | A car whose price is known is priced within a factor of 1.5 of it. On the fixture that is three cars at the quartiles of its rows against the generator's formula, and on the real bundle a BMW 116, a BMW 320 and a Porsche 992, requested with the required fields alone, against the median price of comparable training listings. | `b1`, `lgbm-basic`, `lgbm-extended` |
| Invariance (INV) | A column that is not a feature (`vin`, `seller_group_id`, the label itself) leaves every prediction bit-identical. 10 km more moves at most 5 % of the predictions by more than 1 %, and so does a first registration one day earlier, which is asked of the fixture models only: the real registration dates are a month apart, so a day crosses no split of a tree there. | all four |
| Directional expectation (DIR) | 20,000 km more or a year of age lowers more predictions than it raises, and 20 kW more raises more than it lowers. | `b1`, `lgbm-basic`, `lgbm-extended` |

The two bounds on a share are counted over all rows, because a boosted tree is a step function and not monotone row by row, and a row that does not move counts for neither side of a direction.
`b0` is a lookup on make, model and a two-year age band, so it has no mileage or power to react to, and `tests/test_model.py` checks what it answers by hand.
Every type runs in CI on the models trained from the synthetic fixture.
The cases on the real bundle, over the real validation rows, run in a developer's `make test` once `dvc pull` has restored `models/` and the feature matrices, and are skipped in CI, which has no data.

Stages
------

One module per stage, which is what lets a `deps` entry name exactly the code that stage runs ([EDN-28](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).

| Stage | Module | Writes |
|---|---|---|
| `download` | `recommenditos/data/download_raw_dataset.py` | `data/raw/listings.parquet` |
| `profile-data` | `recommenditos/data/profile_data.py` | `reports/figures/data-composition.{csv,pdf}` |
| `preprocess` | `recommenditos/data/preprocess.py` | `data/interim/listings.parquet` |
| `configure_gx` | `recommenditos/data/gx_context_configuration.py` | `gx/`, the Great Expectations context |
| `validate-data` | `recommenditos/data/validate_data.py` | `reports/data-validation/`: the summary, the validation results and the Data Docs; a failed expectation fails the pipeline |
| `split` | `recommenditos/data/split_data.py` | `data/processed/{train,validation,calibration,test,holdout_es}.parquet`, `supported_makes.json` |
| `comparables` | `recommenditos/data/build_comparables.py` | `data/processed/comparables.parquet`, the index `/v1/comparables` serves |
| `monitoring_samples` | `recommenditos/data/monitoring_samples.py` | `data/monitoring/`, the samples M6's replay sends and the drift job compares with (see [below](#the-monitoring-samples)) |
| `features` | `recommenditos/data/build_features.py` | `data/processed/features/<set>/` |
| `train` | `recommenditos/modeling/train.py`, and `intervals.py` for a variant with a price range | `models/<variant>/`, `reports/emissions/<variant>.csv` |
| `evaluate` | `recommenditos/modeling/evaluate.py` | `metrics.json`, `reports/metrics/<variant>.json`, `reports/metrics/{segments,masked-inputs,interval-coverage-by-make}.csv` |
| `compare-energy` | `recommenditos/modeling/compare_energy.py` | `reports/figures/energy-vs-error.{csv,pdf}` |
| `compare-segments` | `recommenditos/modeling/compare_segments.py` | `reports/figures/error-by-segment.pdf` |

`profile-data`, `features`, `evaluate` and the two `compare` stages have no equivalent in the [course demo](https://github.com/mlops-2627q1-mds-upc/MLOps-2627q1-demos).
Its text model needs no feature engineering, and it asserts its metric threshold inside `tests/test_model.py` instead of producing a metrics artefact, which is not enough for the gate [NFR-01](specification.md) describes.
`metrics.json` is deliberately narrow: `dvc metrics show` renders one column per JSON leaf, so its 42 leaves (36 of them non-null) are read with `dvc metrics show --md` and the per-variant record, the per-segment table and the masking sweep go to `reports/metrics/` instead.
Five of those leaves are not measurements but provenance - `data_source` and each variant's `estimator` - because a number is only readable as a result once the file says which data produced it and which model answered.
`dvc metrics diff` is long-format and lists only the leaves that changed, which is what compares two model versions across a merge.

Two stages iterate a mapping in `params.yaml` with `foreach`, so they are named after the item rather than its position: `features@basic`, `train@lgbm-extended`.
Each declares only its own slice under `params:`, so changing one variant's hyperparameters retrains that variant and no other.

`train` also declares the `request` block, which lists the fields FR-01 requires of a request, so that every other input field of a feature set is optional.
A variant that names `blanked_copies` is fitted on its training rows plus copies of them with optional fields set to what an omitted field is, and the block says which fields those are.
Today that is `lgbm-basic`, with one copy of every row that omits all six optional fields and one that omits a random subset, because a request carrying only the required fields was almost absent from its training rows ([EDN-82](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
A stage's `params` cannot be conditional, so a change to the block retrains every variant, and those without copies refit to the same trees.
`evaluate` reads the same block for the fields SC-06 masks, so the two stages cannot come to disagree about which fields are optional.

A variant that names `intervals` also fits UC2's price range in the same stage, the same measured fit and the same MLflow run ([EDN-85](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
Today that is `lgbm-basic`.
Three quantile LightGBM models, at 5 %, 95 % and 50 % and with the variant's hyperparameters, are fitted on the training rows plus one copy that omits every field but `make` and one that omits a random subset; `request.price_range_required_input_fields` says that `make` is the one field FR-02 requires.
They are early-stopped on the validation rows with copies drawn the same way.
MAPIE's `ConformalizedQuantileRegressor` then computes the two conformity offsets on the `calibration` split, with the same kinds of copies, and the bundle stores the boosters (`interval_{lower,upper,median}.txt`) and the offsets (`model.json`, `intervals`).
`train` reads the `calibration` matrix only for such a variant, and no stage reads it for anything else.
Serving adds the offsets to the boosters' predictions itself, so the API image needs no MAPIE, and `tests/test_intervals.py` checks that the served range equals MAPIE's on the same rows.
`evaluate` measures SC-05 on the test split for every variant whose bundle carries the range, as the coverage and mean relative width for full inputs and for P1, and reports it as not measured for the others.
It also writes the same two figures per make and scenario, with the test rows of each make and a judgement against the band, to `reports/metrics/interval-coverage-by-make.csv`; a make under `sc05_min_make_rows` is reported and not judged, and the table never enters the gate (issue #108, [model card](model-card.md#coverage-per-make)).

`train` measures the energy of its fit with CodeCarbon and nothing else of the stage (issue #38).
CodeCarbon's row for the fit goes to `reports/emissions/<variant>.csv`, uncached so that a retrain's energy is in the pull request diff, and into the MLflow run beside the accuracy metrics `evaluate` appends.
CodeCarbon appends to that file, and DVC deletes a stage's outputs before running it, so after `dvc repro` it holds exactly the one row of the fit that produced the model; a run outside DVC appends a row, and the model's `model.json` names its own by CodeCarbon's run id.
`compare-energy` joins each model, its emissions row and its metrics on those ids into the table and figure the report's energy section cites.
On the machines we train on, the figure is CodeCarbon's estimate from the CPU's TDP and the fit's CPU time plus a constant for the RAM, not a meter reading: `recommenditos/modeling/energy.py` says how to read it.
The fit's CPU time is more than its wall time although `train.num_threads` is 1, because that setting pins LightGBM's boosting and not the predictions behind the training and validation L1 in the model record ([model card](model-card.md#determinism), issue #113).
`b1`'s Ridge fits and predicts on one BLAS thread (#215), and fits on OpenBLAS's Haswell kernel, which `train` selects before numpy loads (Known gaps below).

`comparables` writes the index of real listings that `POST /v1/comparables` returns for UC2 (FR-09), and the API image carries it beside the bundle (FR-12).
It is not written under `models/`, because `evaluate` and `compare-energy` depend on that whole directory and a file there would mark both as changed.
It indexes the `train` and `validation` frames and no other, so no listing of the `ES` holdout (EDN-03), test or calibration can reach it; the `ES` listings of the sellers `split` puts into train and validation are in it like any other (EDN-102).
It also reads the holdout, only for its sellers, and refuses an `ES` row of a held-out seller should a changed `split` ever let one through, because a replayed `ES` listing would then find its own dealer's listings among its comparables.
Its contract, `COMPARABLES_SCHEMA` in the stage's module, selects the key features and the price, so no PII column (NFR-08) and not the `seller_group_id` pseudonym reaches the index; it is kept out of `recommenditos/schema.py` because every stage depends on that module, and a contract added there would rerun the whole pipeline.
`age_years` is each listing's age on the snapshot date, from the function the `features` stage uses, and the rows are sorted by make, model, age, mileage and price, so a rerun writes the same bytes and the API breaks a tie the same way every time.
Measured on the real snapshot (2026-10-20, the earlier index): 70,172 listings of 25 makes and 596 make-model pairs, 1.87 MiB on disk; the current index (md5 `8d7cbe4c`, measured 2026-11-30) holds 72,830 listings of 25 makes and 587 make-model pairs, 1.90 MiB; how much memory the API spends on it is in the [API docs](api.md#comparables).
The stage tracks nothing to MLflow, like every stage but `train` and `evaluate`.

Three stages draw the figures the report prints, so that each is built from the artefact it shows and `dvc repro` redraws it when that artefact changes.
`profile-data` counts the raw listings per make and per country, `compare-energy` is described above, and `compare-segments` draws the test error of the variant `report.candidate_variant` names in every level SC-04 checks, against the criterion's bound.
All three import `recommenditos/plots.py`, which holds the colours, the font sizes and the axis treatment, and declare it as a dependency, so a change of style redraws every figure.
The figures are PDFs, uncached like the other report artefacts, so Git tracks them and a redraw is in the pull request's diff.
The LaTeX build cannot read `reports/figures/`, so each figure the report includes is committed a second time in `reports/latex/figures/`, and `tests/test_committed_outputs.py` fails when a copy differs from the stage's output.

The contract
------------

`recommenditos/schema.py` is what the stages code against instead of against each other.
It describes **structure**: which columns exist, their dtype and whether they may be null.
Value rules - date and price bounds, ranges, fill rates - are **data quality** and live in the Great Expectations suites (see [Data validation](#data-validation)), because the two answer different questions.
A structural break is a bug in our code; a value break is a change in the data.

```python
from recommenditos.pipeline import read_frame, write_frame
from recommenditos.schema import INTERIM_SCHEMA

frame = read_frame(path, INTERIM_SCHEMA)  # validates after reading
write_frame(frame, out, INTERIM_SCHEMA)  # conforms before writing
```

`conform` selects the contract's columns in its order and casts them.
Because it selects, a column the contract does not name cannot reach an artefact: the PII columns [NFR-08](specification.md) forbids are kept out structurally, not by every stage remembering to drop them.

That guarantee starts at the interim frame, not before it.
The raw layer deliberately keeps the published file's PII columns, because preprocessing hashes `seller_company_name` and the location into the split's group key before dropping them, and it is pushed to the remote like any other stage output (EDN-20).
The pushed Parquet therefore holds the published file's personal data, which is the exposure EDN-20 weighed.

Both halves exist because Parquet preserves whatever dtype it is handed rather than normalising it.
Without an explicit cast at each boundary the frames drift apart stage by stage, and the stage that notices is never the stage that caused it.

Three contracts are defined:

- `RAW_SCHEMA`, the 75 columns of the AutoScout24 snapshot as published.
- `INTERIM_SCHEMA`, what `preprocess` writes: row-filtered, PII-free, deduplicated, carrying `log_price` and the hashed `seller_group_id`, but not yet feature-engineered.
- `PROCESSED_SCHEMA`, what `split` writes once per set. The split moves rows between files; it does not change columns.

Feature matrices depend on `features.sets` in `params.yaml`, so they come from `feature_schema(columns, name=...)` rather than from a constant.
A feature set naming a column no stage produces fails there, with the offending name, instead of producing a matrix that is quietly missing a column.

They also depend on the **data**, which a params-derived contract cannot express: which equipment items cleared the frequency threshold, and which levels each categorical has.
So the `features` stage writes what it actually built as `feature_space.json` beside its matrices, and every stage that reads a matrix loads that rather than rebuilding it.
A categorical carries its level list, because a code is a level's position: two frames over the same levels in a different order hold different numbers under the same dtype name.
`Schema.conform` therefore casts to the **declared** levels rather than inferring them from the frame in front of it, which is what lets a stage encode a subset, a rebuilt frame or a one-row request and get the numbering the model was fitted on.
`build_features.FeatureSpace.load(directory, name=...)` is the one entry point for a consumer that needs the contract, the vocabulary or a frame cast against them.

The supported makes
-------------------

The model is fitted, and the SC-01 to SC-06 gate measured, only on the makes the API serves ([EDN-05](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
Three stages share that rule, and each has one job in it:

- `split` **records** the list and writes it as `data/processed/supported_makes.json`, but removes no row.
  It stays a lossless partition, so EDN-05's threshold can be revisited without re-running the split, and no row disappears without an artefact saying where it went.
- `features` **applies** it, in `build_features.served_rows`, and is the only stage that does.
  It restricts all five frames - train, validation, calibration, test and the `ES` holdout - and it does so before the vocabulary is built, so the `make` levels, the equipment columns and the `model_version` levels are decided by served training rows alone.
  It declares the artefact as a dependency, so changing `split.min_listings_per_make` reruns the matrices, the models and the metrics.
  It also refuses a supported make that no training row holds, naming it: `split` counts support over all four sets, so after a change to `seed` or to the threshold every seller of a make can land outside train, and the API would then accept a make the model has never seen.
- `train` and `evaluate` **check** it, with `build_features.check_served_makes_only`, rather than filtering a second time.
  Each refuses a matrix holding a make outside the list, a row with no make level, or a `make` level the list does not name, and says that the matrices and the list come from different runs.
  A second filter would never remove a row from matrices `features` wrote; on any other matrices it would quietly repair the rows while keeping a feature space decided over another population, which is the one outcome worse than a failure.
  `evaluate` takes the list out of the model's own metadata, so the evaluated population is checked against the trained one, and `check_make_levels_are_served` then refuses a per-make SC-04 segment outside it.

This arrangement owes four guarantees, and each has an owner and a test:

1. The filter is applied to train, validation, calibration, test **and** the `ES` holdout.
   **`features`**, asserted by `tests/test_features.py::test_every_frame_the_stage_writes_holds_only_supported_makes`.
2. The filter is applied **before** any training-derived vocabulary or statistic is computed - the equipment multi-hot columns, a category encoding, a mean, a quantile.
   **`features`**, asserted by `tests/test_features.py::test_the_vocabulary_is_decided_by_the_served_training_rows_alone`, whose training rows are built so that the `make` levels, the equipment columns and the `model_version` levels each come out differently if a single unserved row is counted.
3. `evaluate`'s per-make segments are restricted to the listed makes, or SC-04 reports a segment the API answers with a 422.
   **`evaluate`**, through `check_make_levels_are_served`.
4. A test asserts that the frames reaching a model contain only supported makes, so the guarantee is checked rather than intended.
   The two tests above, plus `tests/test_model.py::test_the_model_is_fitted_on_the_supported_makes_only` and `tests/test_pipeline.py::test_the_reported_population_is_the_served_population`.
   Every one of them first asserts that its input holds an unsupported make, and the last two count against the frames `split` wrote rather than against the matrices, so none can pass by the filter being unnecessary.

Measured on the committed split (2026-11-05), the filter removes 1,490 of the 103,003 split rows and moves every realised split share by at most 0.08 pp, so it does not disturb the split proportions.
Per frame: train keeps 62,708 of 63,547 rows, validation 9,147 of 9,283, calibration 9,400 of 9,586 and test 20,258 of 20,587.
Of the 2,402 `ES` holdout rows the holdout matrix keeps 2,355, which is the count of the `ES` rows the API accepts under FR-04; the 47 it drops are requests the API refuses before the model sees them.
The matrix is the holdout as the model receives it, and it is not what M6 replays: the full request cannot be rebuilt from it, because the basic matrix lacks the request fields outside its feature set, such as the equipment lists and `weight_kg`, and a category the training rows lack has become missing.
The replay sends the `es` sample (`data/monitoring/es.jsonl.gz`) instead, which `monitoring_samples` draws from the 2,402 rows of `data/processed/holdout_es.parquet` without those 47 and the 89 that are no valid request, so it holds 2,266 ([The monitoring samples](#the-monitoring-samples)).
The holdout matrix's `country_code` is `ES` in every row since #303, because `ES` is a training level now (the vocabulary takes the levels of the train rows); before it, with no `ES` row in train, it was empty throughout ([EDN-18](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)); the filter removes rows and leaves that encoding as it was.
The 1,437 out-of-scope rows would **not** inflate the reported metrics - rare makes are harder, so a pooled figure computed over them is if anything pessimistic.
The problem they pose is a different one: the reported population would not be the served population.

The split
---------

`split` assigns whole sellers to train, validation, calibration and test by a hash of `seed` and the seller key, at 60/10/10/20, after the `ES` holdout has left, and it stratifies on nothing ([EDN-32](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
That keeps two properties a stratified assignment gives up.
A clean clone reproduces the split from the seed and the key alone (NFR-06), and adding sellers leaves every seller already there in its set, which is what makes FR-15's retrain with `ES` comparable to the model before it.
Measured on the real snapshot, a stratified-group split on `make` would move 47.6 % of the existing rows if the 2,402 held-out `ES` rows joined the pool, and the hash split moves none.

### The `ES` holdout

`split` holds out the `ES` listings of a share `split.holdout_seller_share` of the `ES` sellers, 0.4, and splits the other `ES` sellers like any other seller ([EDN-102](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
A seller is held out when the SHA-256 of `seed`, `ES` and its key falls below the share (`held_out` in `split_data.py`), so the choice depends on the seed and the key alone, a seller's listings land on one side, and a seller held out at one share is held out at every larger one.
FR-15's retrain learns the market from the sellers in the pool and is measured, in the replay, on the `ES` sellers it never saw.
A share of 1 holds out the whole country, which is how the models before 2026-11-05 were built; the retrain at 0.4 was promoted by [#303](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/303), so the committed `dvc.lock` and the numbers on this page describe that split.
The `ES` sellers that join the pool move no other listing between sets (`tests/test_split.py`), so the models before and after differ by the `ES` training rows alone.
A held-out seller's listings outside `ES` stay in the pool, as before (EDN-03); on the real snapshot no seller lists in both.

A `dvc repro` with share 0.4 on the laptop (2026-11-05) gave the split that the runner's retrain reproduced and #303 committed:

| What | Whole country (before #303) | Share 0.4 (committed) |
|---|---|---|
| `ES` listings held out, of 6,079 | 6,079 of 1,933 sellers | 2,402 of 804 sellers |
| Of them valid requests, the replay's `es` sample | 5,779 | 2,266 |
| `ES` listings in train, validation, calibration, and test | 0 | 2,367, 291, 417, and 602 |
| `ES` share of train | 0 % | 3.7 % |
| Largest seller's share of the pool | 3.41 % | 3.28 % |
| Supported makes | 11 | the same 11 |


The price is that the sets are only as comparable as the draw makes them, so that is measured rather than assumed.
`reports/analysis/split_strategy.py` reports the committed split set by set, puts it beside 1,000 other seeds of the same assignment, and refits the candidate on 20 other splits; the [model card](model-card.md#how-comparable-the-sets-are-and-how-much-a-figure-moves-with-the-split) holds the tables and what they say.
Three rules follow from it:

- **`seed` is not a tuning knob.**
  Changing it reshuffles the sellers, so it is a new split, and every figure and any FR-15 comparison starts over.
  No seed is chosen for a better mix or a better number.
- **A figure of the committed split is reported with its spread.**
  On the current pool the candidate's test MdAPE of 6.80 % comes with a standard deviation of 0.26 pp over the 20 other splits, and the 17.64 % of cars older than 20 years with their mean of 18.13 %.
- **The script is re-run when what it measured changes**: the snapshot, the scope, the split ratios, or the candidate and its hyperparameters, because the spread is that model's on that pool.

Data validation
---------------

`validate-data` is the gate between preprocessing and the split, and it checks the raw and the interim frame in two layers ([EDN-68](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
Each frame is first read against its contract, then run through the Great Expectations suite `configure_gx` built for it.
A failure in either fails the stage, and because `split` depends on the stage's summary, the pipeline stops there.
A frame that breaks its contract is not handed to its suite, whose expectations assume the contract holds.
A suite with no expectations, or a run that returns fewer results than its suite holds, fails the stage too, so no suite can pass by checking nothing.

| Rule | Raw frame | Interim frame | Bounds from |
|---|---|---|---|
| Column list, dtypes and non-null columns | asserted | asserted | `schema.py`, generated |
| No PII column (NFR-08) and no `is_used` (EDN-23) | - | asserted, through the column list | `schema.py` |
| `registration_date` at or before the reference date | tolerated up to `validate.raw_mostly` | hard | `reference_date` |
| `price` inside the training range | - | hard | `preprocess.price_min_eur`, `preprocess.price_max_eur` |
| `mileage_km_raw` inside the range FR-03 accepts | tolerated up to `validate.mileage_mostly` | tolerated up to `validate.mileage_mostly` | `validate.mileage_min_km`, `validate.mileage_max_km` |
| `make`, `body_type` and the four equipment lists filled ([#78](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/78)) | tolerated up to `validate.required_filled_mostly`: a gap in a scrape is reported here, not as a contract error in `download` | tolerated up to `validate.required_filled_mostly`: a check on preprocessing | `params.yaml` |
| At least `validate.min_rows` rows, and `registration_date` and `mileage_km_raw` filled up to `validate.filled_mostly` | asserted | asserted | `params.yaml` |
| `has_full_service_history`, `non_smoking`, `is_rental` boolean and non-null (EDN-23) | through the contract | through the contract | `schema.py` |

The raw suite sees the published file with one change: `registration_date` is parsed by the interim contract's own cast, because Great Expectations 1.23 cannot bound a text date.
It has no price rule, because the published file runs from 1 EUR to 13.5M EUR and the range is a filter preprocessing applies.
The mileage range is the opposite case: a check and not a filter, so the published file's three readings above 1,000,000 km reach the cleaned frame, and the rule tolerates a few on both frames while still failing on a systematic break such as a scrape in another unit.
Two rules are deliberately absent.
That `is_used` agrees with `offer_type` would fail the published file by design, because a `False` there means "not asserted" (EDN-23).
The supported-make list is computed by `split`, after this stage, and applied by `features` (see [The supported makes](#the-supported-makes)), so no frame this stage sees is meant to satisfy it.
The docstring of `recommenditos/data/gx_context_configuration.py` gives each rule's reason.

What the stage writes, all under `reports/data-validation/`:

- `summary.json`, git-tracked: per frame whether it passed, its row count, how many contract expectations ran and which failed, and every rule with its bounds and what it found. It carries no run id and no timestamp, so its diff in a pull request is what the data did.
- `data-docs/`, the Data Docs rendered from the run. Open `data-docs/index.html` in a browser; `dvc pull reports/data-validation/data-docs` brings them to a clone.
- `results/`, the full validation results the Data Docs are rendered from.

The results and the Data Docs are byte-stable: a rerun on the same data and the same `gx/` writes the same bytes, so a rerun leaves the stage's hashes in `dvc.lock` as they were ([#289](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/289)).
Great Expectations stamps every result, its path and its Data Docs page with the moment of the run, so the stage stores its run under the snapshot it validates instead: run name `snapshot-2025-11-08` and run time `reference_date`.
Great Expectations would also write that time in the machine's time zone, in the stored results and on the Data Docs' index page, so the stage makes both calls that ask for the zone answer UTC while it runs, on every platform.
The Data Docs therefore show `2025-11-08 00:00:00 UTC` as the run time, whoever renders them; when a validation was computed is in the commit that recorded its `dvc.lock`.
`configure_gx` gives the results store a fixed id instead of a fresh UUID, and its Data Docs views number the page's collapsible blocks instead of giving each a random id, and load the logo without the render time and the context's id in its URL.
The same views load the logo and the favicon from the site's own `static/images/` at every page depth: Great Expectations 1.24.1 points the logo at an S3 bucket that answers 301 and the favicon of a validation page one level too high, so the views patch the two templates (`_TEMPLATE_FIXES`), and the stage's test checks that every page's logo and favicon is a file of the site ([#335](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/335)).
Each validation page names its data asset (`raw`, `interim`): the page's header reads the name only from `meta.batch_spec`, where a dataframe asset has none, so every page said "Data asset: None", and the stage copies it there from `active_batch_definition` when it stores the result again.
The name then reaches the page title and so the breadcrumb, where it would repeat the suite's, because the two share a name, and the patched `top_navbar.j2` drops it there ([#347](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/347)).
Great Expectations logs an exception that stops a page instead of raising it, so after rendering the stage counts the site and fails when the index is empty or a stored result or suite has no page.
The pages still load their scripts and styles from public CDNs, so the Data Docs need a network connection for those.
`tests/test_validate_data.py` runs the stage twice on the fixture as DVC does, each run in a process of its own with the outputs deleted first, off Windows in two time zones, and fails when any file differs.

`gx/` itself is `configure_gx`'s output, cached and pushed rather than committed.
Great Expectations writes a fresh UUID into every object it saves and ignores one passed in, so two builds from the same code differ in six of the nine files a context holds, and a committed store would be a diff on every rebuild.
The definition of the suites a reviewer reads is the module that builds them, and the store is rebuilt from scratch on every run, so it cannot keep a rule the module no longer defines.
To rebuild it by hand, run `uv run dvc repro configure_gx`.

On the real snapshot the stage takes 11 s and peaks at 2.2 GB of RAM, most of it the raw frame itself.
Great Expectations would take that to 14 s and 4.4 GB by hashing the whole frame into a fingerprint for each run's markers, so `validate-data` switches the fingerprint off (`reports/analysis/gx_fingerprint_cost.py`).

Parameters
----------

Everything configurable lives in `params.yaml`: the seed, the reference date, the scope bounds, the split ratios, the feature sets, the request contract of FR-01, the model variants and the thresholds behind SC-01 to SC-06.
Paths do not: they stay in `recommenditos/config.py`, derived from the repository root, so nothing in the project depends on a machine-specific absolute path.

This is a deliberate improvement on the demo, which keeps the same settings as Python constants in `config.py`.
A parameter change reruns the stages that read it, `dvc params diff` shows what changed between two commits, and `dvc exp` can sweep them.

Tuning a hyperparameter
-----------------------

A committed hyperparameter changes only through this protocol ([EDN-73](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
The protocol exists because a sweep chooses among many noisy comparisons, so the best-looking point is the one most likely to look better than it is, and because the test split must never take part in a choice it is later asked to judge.
Its decision step is `recommenditos/modeling/tune.py`, which fits every point of a grid, measures and tracks each fit, and decides on the validation split; queued `dvc exp` runs can **screen** a wider set of candidates first, but they are optional.

Five terms carry it:

- **Sweep:** one search run for one variant over one small grid of hyperparameter values, for example `lgbm-extended` over `learning_rate` x `num_leaves`.
  It fits every point of the grid plus the *reference* (the values committed in `params.yaml`), compares each point with the reference on the validation split, and ends in one verdict: keep the reference, or adopt one point.
  Its id, for example `88-lgbm-extended-lr-leaves`, is the `sweep` tag of its MLflow runs.
- **Point:** one combination of values in a sweep, for example `learning_rate=0.025;num_leaves=255`.
  One point is one fit and one MLflow run.
- **Bootstrap:** how a sweep decides whether a point is really better than the reference or only lucky on these particular validation rows.
  Every point predicts every validation row, and the rows are then resampled 2,000 times: each draw picks the validation sellers at random with replacement (2,926 of them) and takes all their listings, because listings of one dealer are alike and the split is grouped by seller (EDN-14).
  In every draw, each point and the reference are scored on the same resampled rows (*paired*), so shared luck cancels, and the difference in validation L1 is recorded.
  The 2,000 differences give a 95 % interval per point.
- **Simultaneous interval:** with eleven points compared against one reference, one of them clears a single 95 % interval by chance in up to about one sweep in four (the winner's curse).
  The max-statistic bootstrap therefore widens all intervals, by a multiplier of about 2.8 instead of 1.96, until they hold together in 95 % of the draws.
- **Sweeps on a split:** the same curse acts across sweeps, because every sweep decides on the same validation rows.
  Since issue #117 the 5 % is therefore split between them (Bonferroni): the k-th sweep on a validation split holds its intervals together at the level 1 - 0.05/k, the level at which k sweeps together adopt a lucky point in at most 5 % of cases.
  k counts every sweep that has decided on the current validation split, this one included, and starts again at 1 when the split changes.

And these rules:

- **The split is validation.** The search reads the `train` and `validation` matrices and the validation frame's seller groups, and nothing else, so neither the test nor the calibration split takes part in a choice; a test runs a sweep with both files deleted.
  The test metrics of an adopted value are read once, by the committed `dvc repro`, after the choice is made.
- **The metric is `validation_l1_log_price`**, which `train` logs to MLflow and writes into `model.json`.
  It is what early stopping reads, and on this data its bootstrap intervals are about 2.5 times narrower than MdAPE's relative to the value, so it can resolve differences MdAPE cannot. Validation MdAPE is reported beside it and decides nothing.
- **A value replaces the committed one only when the difference is resolved for the whole sweep at once.** A point is adopted only when its simultaneous interval of the validation L1 difference lies entirely below zero, and when several do, the one with the lowest validation L1.
  The interval is at the sweep's family level, 1 - 0.05/k, which `--sweeps-on-split k` sets. Its default of 1 keeps the 95 % the sweeps before issue #117 used.
  On this validation split that resolves a difference of about 1 % and nothing smaller: in the four sweeps of issue #88 the simultaneous half-widths ran from 0.0008 to 0.0015, which is 0.8 % to 1.6 % of the reference's validation L1 (0.100 for `lgbm-basic`, 0.097 for `lgbm-extended`), and the best point of any sweep was 0.4 % better.
- **Every point is decided by early stopping.** The search fits every point at a ceiling of 20,000 trees, far past the curve, so the comparison is between early-stopped models (EDN-73); a point the ceiling still ended is flagged and never adopted.
  The search's validation figures are optimistic, because early stopping picks each point's tree count on the same validation rows that score it.
- **The reference is always fitted.** It is the variant as `params.yaml` has it, with any `--fix` applied, whether or not the grid names it, because every difference is taken against it.
- **Every fit is measured and tracked** (issue #88). Each one is wrapped in `energy.measure` exactly as `train` wraps its fit and logged as its own run in the MLflow experiment `recommenditos-price-tuning`, so `recommenditos-price` holds only pipeline runs. A point's run is tagged `sweep`, `sweep_role=point`, `point`, `is_reference` and `variant` when it opens, so the run of a fit that fails still names its sweep and point, and carries its hyperparameters under the names `train` uses, its validation L1 and MdAPE, its fit time and its energy, but no model bundle; one `sweep_role=summary` run carries the sweep's totals, its verdict and its `reference_point`.
- **MLflow is a sweep's only store** (EDN-73). Its record is uploaded to its summary run, under `results/`: `sweep.json`, every fit, comparison, total and the verdict; `sweep.txt`, the same as a table, which is also logged to the console when the sweep ends; and `emissions.csv`, CodeCarbon's row for every fit, with the columns that say how each figure was produced. Nothing of a sweep is written into the repository.
  The four sweeps of issue #88 ran before the two files got these fixed names, so their summary runs hold `<sweep id>.json` and `<sweep id>.txt` instead.
  Their runs' `git_commit` tags name commits of pull request #101's branch, which a squash merge keeps out of `main` and GitHub keeps under `refs/pull/101/head`.
- **The search's energy is not the product's.** It is never written to `reports/emissions/<variant>.csv`, which holds the fit that produced the model. NFR-10's 15-minute budget is for that final fit; the search runs outside `dvc repro` and is reported on its own ([specification](specification.md) NFR-10).

The grids of issue #88, one sweep per variant and grid, run from the repository root after `dvc pull`.
The runs go to DagsHub through `.env`, as the pipeline's do. Because MLflow is the only place a sweep's results are kept, a sweep refuses to start when tracking is not configured, and fails rather than carrying on when the server cannot be reached, instead of fitting every point and keeping nothing.

```bash
uv run python -m recommenditos.modeling.tune lgbm-basic \
  --grid learning_rate=0.025,0.05,0.1 --grid num_leaves=31,63,127,255 --sweep 88-lgbm-basic-lr-leaves
uv run python -m recommenditos.modeling.tune lgbm-extended \
  --grid learning_rate=0.025,0.05,0.1 --grid num_leaves=31,63,127,255 --sweep 88-lgbm-extended-lr-leaves
```

Then the second grid for each variant, with the first grid's winner fixed - leave out the `--fix` options when the first grid adopted nothing, so the committed values are the reference:

```bash
uv run python -m recommenditos.modeling.tune lgbm-basic \
  --grid min_child_samples=5,10,20,50,100 --fix learning_rate=<winner> --fix num_leaves=<winner> \
  --sweep 88-lgbm-basic-min-child-samples
uv run python -m recommenditos.modeling.tune lgbm-extended \
  --grid min_child_samples=5,10,20,50,100 --fix learning_rate=<winner> --fix num_leaves=<winner> \
  --sweep 88-lgbm-extended-min-child-samples
```

`--grid` takes any key the estimator reads, `min_child_samples` and `reg_lambda` included, which are optional in `params.yaml` at LightGBM's defaults of 20 and 0.0; `n_estimators` and `early_stopping_rounds` are refused, because the search sets them itself.
A sweep id is used once: a second run under it is refused when the MLflow experiment already holds runs tagged with it, which is also what an interrupted sweep leaves behind; rerun it under a fresh id.
The ceiling must be above the variant's `early_stopping_rounds`, and is checked before any run opens.
Since a sweep writes nothing into the working tree, sweeps can follow one another without a commit in between: no sweep's runs are tagged `git_dirty` by another's files.
When the search ran on 2026-10-06, `lgbm-basic`'s first grid repeated EDN-73's twelve fits on the real snapshot: the same best rounds, validation metrics, intervals and verdict, with only the fit times differing because the machine did.
A sweep of `lgbm-basic` run today fits it as the `train` stage does, with the blanked copies of EDN-82, so it would not repeat them.
All four sweeps of issue #88 kept their reference, so the second grids ran without `--fix`; their records are in MLflow, each found with the filter `tags.sweep = "<id>"`, and the verdicts in the [model card](model-card.md#hyperparameters-as-trained) (EDN-73).

Before a sweep, count k from the MLflow experiment `recommenditos-price-tuning`: every distinct `sweep` tag whose runs read today's validation split, which is the same as long as the `md5` of `data/processed/validation.parquet` in `dvc.lock` is.
That file has been unchanged since 2026-10-01, and on it the experiment held seven sweeps before issue #117: the four of issue #88, `116-blanked-fields` (EDN-82), and `blanked-lgbm-basic-lr-leaves` and `blanked-lgbm-basic-min-child-samples` of 2026-10-17.
Issue #117's two sweeps of `reg_lambda`, LightGBM's L2 penalty, optional in `params.yaml` at its default of 0.0, were the eighth and ninth and both decided at k = 9:

```bash
uv run python -m recommenditos.modeling.tune lgbm-basic   --grid reg_lambda=0,1,10,100 --sweeps-on-split 9 --sweep 117-lgbm-basic-reg-lambda
uv run python -m recommenditos.modeling.tune lgbm-extended   --grid reg_lambda=0,1,10,100 --sweeps-on-split 9 --sweep 117-lgbm-extended-reg-lambda
```

Six of the seven earlier sweeps were interval sweeps at 95 %, and all six kept their reference. A stricter level can only turn an adoption into a keep, so at k = 9 their verdicts are the same, and the eight interval sweeps on this split hold the 5 % together.
`116-blanked-fields` was a measurement under its own rule (EDN-82), not an interval sweep, and is counted in k to be conservative.
Both kept 0 on 2026-10-20, so `params.yaml` and `dvc.lock` are unchanged, and the verdicts are in the [model card](model-card.md#hyperparameters-as-trained).
A sweep after them uses k = 10, and so on. Should an earlier sweep have adopted a point, it would be rechecked at the new k.

Screening, when a wider set of candidates is worth a look before the decision step, is one queued experiment per point, targeted at the variant's `train` stage:

```bash
set -a; . ./.env; set +a   # the queued workspace is built from the commit, without the gitignored .env
uv run dvc exp run --queue -n lr-0025 \
  -S train.mlflow_experiment=recommenditos-price-tuning \
  -S train.variants.lgbm-basic.params.learning_rate=0.025 \
  train@lgbm-basic
uv run dvc queue start -j 1   # one fit at a time, so the logged fit times stay comparable
```

Verified on 2026-10-05: the queued experiment runs `train@lgbm-basic` alone - the stages before it are skipped as unchanged and `evaluate` is never reached - and the worker inherits the exported tracking variables.
Read the screening results in MLflow, not in `dvc exp show`: because `evaluate` does not run, every experiment carries its parent commit's `metrics.json`, so the test metrics `dvc exp show` prints are the committed model's and say nothing about the point.
`uv run dvc exp remove <name>` discards an experiment once it has been read.
The decision step does not read the screening runs back, although their bundles are kept: the paired comparison needs every validation row's prediction from each point and from the reference, and a re-fit at a ceiling far past the curve gives every point its early-stopped model.

A value that passes is adopted like any other parameter change: edit `params.yaml`, run `dvc repro` with `RECOMMENDITOS_REQUIRE_TRACKING=1`, commit the lock and the metrics, and record the choice in the EDN with the interval behind it.
`reports/analysis/tuning_sweep.py`, EDN-73's original evidence, imports the same statistics from the module.
It reproduces its results file at the commit it was run on: it fits `lgbm-basic` on its training rows alone, and since EDN-82 the variant adds blanked copies of them, which that script does not ask for.

From a run to its inputs
------------------------

Every MLflow run the pipeline makes names the committed state that produced it ([NFR-14](specification.md)).
`train@<variant>` opens the variant's run and `evaluate` appends its metrics to it (EDN-55), and the tracking seam, `recommenditos/provenance.py`, tags it with what each stage was produced from:

| Tag | Set when | What it identifies |
|---|---|---|
| `git_commit`, `git_dirty` | `train` opens the run | The commit the fit ran at, and whether the working tree had changed since. |
| `train.deps.<path>` | `train` opens the run | Each dependency of `train@<variant>`, by the hash `dvc.lock` records for it under that stage. |
| `evaluate.git_commit`, `evaluate.git_dirty` | `evaluate` resumes the run | The same for the evaluation, which can run at a later commit than the fit: a change to `evaluate.py` alone reruns only `evaluate`. |
| `evaluate.deps.<path>` | `evaluate` resumes the run | Each dependency of `evaluate`, by the hash `dvc.lock` records for it under that stage. |

`git_dirty` does not count what `dvc repro` writes itself: `dvc.lock`, which DVC rewrites after every stage, and the outputs it does not cache, which git tracks instead, here `metrics.json`, `reports/metrics/`, `reports/emissions/`, the tables and figures in `reports/figures/` and `reports/data-validation/summary.json`.
Git must hand those back byte for byte, because `dvc.lock` records them by their MD5, so `.gitattributes` marks each of them `-text` and `tests/test_committed_outputs.py` fails for one that is not.
So the runs of a clean commit reproduced with `dvc repro` are tagged clean, and `true` means a change somebody made, an untracked file included; `unknown` means git named the commit but could not read the tree's status.
The one write of DVC's that still counts is the line it adds to a `.gitignore` the first time a new cached output is produced, because that file is also the hand-written `.gitignore` of the repository root; commit the line, and the next run is clean.

The input hashes are computed through DVC's own API when the stage starts, and DVC records the same values in `dvc.lock` once the stage has finished: an MD5 for a file and an MD5 with a `.dir` suffix for a directory.
So for the runs of a committed `dvc repro`, every `train.deps.<path>` equals the `md5` the committed lock lists for `<path>` under `train@<variant>`, and every `evaluate.deps.<path>` the one under `evaluate`; `reports/analysis/run_provenance_check.py` checks exactly that against the tracking server, for the runs the committed models point at.
A run made any other way - by a test, or by calling a stage module by hand - carries the commit and no input hashes, because its arguments may point it at other files than `dvc.yaml` declares and no lock records what it read.
MLflow cannot remove a tag by setting the others, so when `evaluate` resumes a run a second time after a dependency was dropped from its `deps`, the dropped dependency's `evaluate.deps.<path>` tag stays on the run from the first time; the committed lock is the list to compare against, not the run's tags.

To get from a run back to what produced it:

1. **Code and parameters:** `git checkout` the run's `git_commit`, or `evaluate.git_commit` for the evaluation.
   With `git_dirty: false` the code there is what ran, and every code file has the hash its `deps` tag records, which is the plain `md5sum` of its bytes; `params.yaml` at that commit is what the stage read.
   The commit is the one the pipeline ran from, on the branch of its pull request, so after the squash merge it is reachable through the pull request (`git fetch origin pull/<n>/head`) rather than from `main`.
   That holds only while the commit stays on the branch: a run's `git_commit` tag names a commit of the branch the run was made on, and a rebase replaces that commit with a copy the tag does not name.
   So a branch is not rebased after a tracked run, it is brought up to date by merging `main` into it, or the tracked run is made last.
2. **Data:** a data dependency's hash is its address in the DVC cache and on the remote, so it identifies the input whatever happened to the commits.
   `git log --reverse --format=%H -S <hash> -- dvc.lock` lists the commits that added or removed the hash in the lock, oldest first; the first one added it, and its lock records the input.
   `git checkout` that commit and `dvc pull <path>` restores the file or directory.

Runs made before 2026-10-05 carry a `dvc_lock_md5` tag instead of the input hashes: the MD5 of `dvc.lock` as it stood when that stage started, which for the first stage of a `dvc repro` is the previous run's lock and for every later one a lock that only existed mid-run, so it is never the lock that records the run.

The test fixture
----------------

`recommenditos/data/synthetic.py` generates a schema-valid stand-in for the raw file.
It is **generated, never sampled**: the catalogues it draws from are the public make and model names and category value sets already published in the [dataset card](dataset-card.md).
The raw file is DVC-tracked and available (EDN-25), so this is not about availability; it is that a fixture is committed to Git, and a sample of real listings would put personal data in the repository rather than behind a DVC pointer (NFR-08).

Every edge case the pipeline rules exist for is guaranteed present whatever the row count, so a stage test can assert against it rather than hope for it: a listing registered after the snapshot, a duplicate on the deduplication key, an `ES` listing, a make far below the support threshold, prices outside the training range at both ends, a new car, a pre-registered car, a transporter, a missing registration date, a private seller, and a used car whose `is_used` flag says otherwise.

It also keeps the real make skew and gives each seller several listings, because a seller-grouped split on a flat distribution would be indistinguishable from a random one.

The tests build the frame in memory, so `pytest` writes nothing and no file can go stale.
When something needs the fixture as an actual file - a notebook is easier to poke at with one - `make fixture` writes it to `data/fixture/listings_fixture.parquet`.
That path is gitignored: the generator is the artefact, the Parquet is a convenience, and both come from the same seeded function.

Promoting a model
-----------------

A model is promoted by merging a pull request that changes `dvc.lock` ([EDN-08](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md), FR-12), and from M5 on every merge to `main` deploys.
The `Promotion gate` job of CI (`tools/promotion_gate.py`, a required check, [EDN-12](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)) blocks such a pull request unless the committed verdict passes:

- `metrics.json` is the file the new `dvc.lock` records for the `evaluate` stage (same MD5), so the verdict belongs to the run being promoted and was not edited or left over from an older run.
- `gate_passed` is `true`.
- `deployable_variant` is the model being promoted, which is `report.candidate_variant` in `params.yaml` (the variant put forward for release, [EDN-62](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)).
  The job reads these two leaves and no criterion, so a criterion added to the gate needs no change to it.

On a pull request that leaves `dvc.lock` alone the job succeeds at once; it runs on every pull request because a required check that is skipped never reports.
The person's review of the metrics diff stays on top of it: the job rules out a rejected model, it does not approve an accepted one.
The job cannot tell a promotion from any other change to `dvc.lock`, such as a re-run of the pipeline after a code change, so every pull request that updates the lock needs a passing verdict.
While no variant passes the gate, none of them can merge.

### Retraining on GitHub Actions

The `Retrain` workflow (`.github/workflows/retrain.yml`, [EDN-92](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)) runs the pipeline on a GitHub-hosted runner and prepares the promotion pull request, so a model can be retrained from the repository alone instead of on a laptop.
Use it when a monitoring finding calls for a retrain (FR-15), or when CI's `Pipeline lock (dvc.lock)` check reports stale stages on `main` (see [Working on a stage](#working-on-a-stage)).
Start it under **Actions → Retrain → Run workflow** on `main`, with the reason, which goes into the pull request it prepares; any other branch is refused, because only `main` may use the `dagshub` environment and its token, which can write (NFR-15).
`force` reruns every stage from the Zenodo download, which is NFR-06's clean-clone drill; without it, the run pulls the committed artefacts and reruns only the stale stages.

The run:

1. pulls the committed artefacts from the DVC remote, retried as in [CD](deployment.md#continuous-delivery), and runs `dvc repro` with tracking required, so every training run is in the DagsHub MLflow and the run fails rather than training untracked;
2. stops with nothing to promote when `dvc.lock` did not change;
3. copies the stage figures over the report's copies, tags the MLflow runs it trained with the machine (also when a later stage failed, so no run it trained stays unlabelled), and pushes the artefacts to the DVC remote, retried the same way;
4. commits the outputs to a branch `retrain/run-<run number>-<attempt>` and pushes it;
5. writes the evidence into the run's summary: the model version (the MD5 `dvc.lock` records for `models/<candidate>`, which `/health` reports), the reason, the gate verdict as the Promotion gate check will see it, the metrics of every variant beside the committed ones with their MLflow runs, and NFR-06's comparison with the committed metrics.

The summary starts with a link that opens the promotion pull request with its title and a short body filled in; the body links back to the summary, because the evidence would not fit into a URL.
Read the evidence and open the pull request: that is the person's approval step of [EDN-12](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md), and CI, the Promotion gate included, runs on it because a person opened it.
Merge it once the checks pass; nothing merges by itself.
The workflow does not open the pull request itself: one opened with its `GITHUB_TOKEN` would start no CI, and the setting that lets Actions create pull requests stays off (EDN-92).
To drop a retrain, delete its branch.
That does not undo what the run wrote to shared places before anyone reviewed it: its new MLflow runs and the pushed artefacts stay, unreferenced, and when `evaluate` reran without a retrain, which is the usual case for a stale lock after a change to evaluation code, it reopened the committed runs a laptop trained and overwrote their `evaluate.git_commit` and `evaluate.deps.*` tags and appended its metrics there.
The runs' `git_commit` is the commit of `main` the workflow started from, so the squash merge loses nothing, and the rule against rebasing a branch with a tracked run does not apply to a `retrain/*` branch.
When `main` has moved on or `dvc.lock` conflicts by the time the pull request is opened, run the workflow again rather than merging `main` into the branch.

A forced run takes about 6 minutes on the runner, with at most 3.3 GB of its 16 GB of RAM and 2.4 GB of disk.
Its energy figures are estimates for the runner: CodeCarbon has no energy counter there either and assumes the TDP of the runner's server CPU, 16 W in the last four retrains (AMD EPYC 9V74 and 9V45, Intel Xeon 6975P-C), which puts the `lgbm-basic` fit at 0.28 to 0.42 Wh (0.39 Wh in 97 s in the retrain of [#348](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/348), the promoted model) against 0.59 Wh on the laptop ([model card](model-card.md#environmental-impact)).
The MLflow runs carry `trained_on` and `energy_estimate` tags that say so.
Merging a promotion from the workflow replaces the committed emissions files, `energy-vs-error` and the report's copy of that figure with these estimates, mixed with laptop rows when only some variants were retrained; the run's summary says so at the top.
Since [#258](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/258), #303 and the retrain of #348 merged such promotions, the committed energy files and the NFR-10 tables of the model card and the report are the runner's estimates, with the laptop's quoted beside them as the earlier measurement, and the report's NFR-10 caption has to be updated with every such merge.

The monitoring samples
----------------------

M6 has no real users ([EDN-13](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)), so the replay ([#227](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/227)) sends listings to the API and the drift job ([#228](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/228)) compares each window of logged requests with a training reference (NFR-11).
Both read what the `monitoring_samples` stage writes to `data/monitoring/`, so the listings behind a replay or a drift finding are the ones `dvc.lock` records (NFR-06), and a retrain regenerates the reference from the new `train`.
`uv run dvc pull monitoring_samples` restores them.

| Sample | Drawn from | Listings | What it is for |
|---|---|---|---|
| `reference` | `train` | `monitoring.reference_size`, 10,000 | The drift reference of NFR-11. |
| `control` | `train`, none of the reference's | `monitoring.control_size`, 20,000 | Normal traffic: 20 control windows of 1,000. |
| `es` | the `ES` holdout | every one the API accepts, 2,266 of 2,402 | The drift scenario ([EDN-03](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md)). |

Reference and control are one random permutation of the same rows cut in two, with the top-level `seed`, so a control window is i.i.d. with the reference: EDN-14 measured that a seller-grouped control, which is what `test` is, gets flagged as drift.
The price is that the model was fitted on the control listings, so the error and the coverage the replay measures on them are in-sample and optimistic; they show that the monitoring works, and the model is judged against `metrics.json` instead.
Only listings the API accepts are drawn: a supported make (FR-04) and a body that both `ValuationRequest` and `PartialListing` validate, which needs every field FR-01 requires.
Nothing else reaches the prediction log, so a reference holding other rows would compare every window with listings that can never appear in it, such as the 1 % of supported training listings without `power_kw`.
`manifest.json` counts what was left out of each source and why: of `train`'s 63,547 listings, 839 have an unsupported make and 1,585 are no valid request, and of the holdout's 2,402, 47 and 89.
On the samples of the whole-country split, before #303, the scipy emulation of `reports/analysis/nfr11_check.py` at Bonferroni `0.005 / 23` flags none of the 20 control windows and all 5 `ES` windows, each with at least 12 drifted features besides `country_code`, both on the files as written and on the requests as the replay sends and the log records them, read back with the age rule below.

Every sample is in a random order, so any run of consecutive rows is a random sample of its set and a replay can stop after any window.
Each is written twice, with the same listings in the same order:

- `<sample>.jsonl.gz`, for the replay: one JSON object per line with `listing_id`, `observed_price_eur` and `body`.
  `body` is the request as a client sends it, built by `recommenditos/data/request_body.py`, which the load test uses too: a missing value is left out, never sent as `null`, and the body is valid for `/v1/predict` and `/v1/price-range` alike.
  `registration_date` is the listing's own; the replay shifts it when it sends (see the age rule below).
- `<sample>.parquet`, for the drift job: `listing_id`, `observed_price_eur` and the 23 features EDN-14 validated NFR-11 with, in its representation, derived from the body by `drift_features` with the age on `reference_date`.

| Columns | Type | Test | Missing |
|---|---|---|---|
| `age_years` (on `reference_date`), `mileage_km_raw`, `power_kw`, `nr_prev_owners`, `gears`, `cylinders_volume_cc`, `nr_seats`, `nr_doors` | `float64` | numeric, KS on the non-missing values | null |
| `make`, `body_type`, `fuel_category`, `transmission`, `drive_train`, `seller_type`, `country_code` | `str` | categorical, chi-square | `__MISSING__` |
| `<numeric>__missing` for each of the eight numeric features | `str`, `missing` or `present` | categorical, chi-square | never |

`model` is not a feature: its 349 levels leave well under one expected count per chi-square cell in a window of 1,000 (EDN-14).
`age_years__missing`, `mileage_km_raw__missing` and `power_kw__missing` are always `present`, because their fields are among those FR-01 requires: the drift job's `ChiSquareDrift` accepts such a one-category feature and gives it the p-value 1, so they stay among the 23 ([Drift job](monitoring.md#drift-job)).

The features, the age rule and the month shift are in `recommenditos/data/drift_features.py`, which imports only numpy, pandas and the standard library, so the drift job's own environment (pandas 2, numpy 1.26 for Alibi Detect) can carry a byte-identical copy of it.
The age rule keeps the age of a replayed listing the one the model was trained on:

- The model learned ages on `reference_date`, 2025-11-08, and the API computes a request's age on the day it answers.
- The replay shifts each `registration_date` forward by `months_since_reference(send time)`, the whole months from `reference_date` to the send time (`shifted_registration`).
- The drift job computes the age of a logged request on `as_of_for(answered_at)`, which is `reference_date` advanced by the whole months to the answer time.
- The two shifts cancel to within four days (three for a send in the year after `reference_date`), the most by which the shifted months and the months after `reference_date` differ in length.
  Without the second one a window's ages are up to a month too high (+0.066 to +0.079 years on the 4th of a month), which flags `age_years` in 1 or 2 of 20 control windows and breaks NFR-11's control clause; with it, none of the 20 is flagged at any of four answer times tried.
- A month is complete at 00:00 UTC on the 8th, `reference_date`'s day of the month, not at the end of a calendar month.
  A request sent before that instant and answered after it is read one month older than it was sent; that touches only the requests in flight at the instant, a handful at the replay's rates against a window of 1,000, and is accepted.
- Real traffic, whose registration dates nobody shifts, would be read up to one month younger than the API computed it.
  All M6 traffic is the replay ([EDN-13](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/reports/edn.md): no real users), so the rule is stated here rather than corrected for.
`listing_id` is `<split frame>:<row position>`, for example `train:4711`, so `pd.read_parquet("data/processed/train.parquet").iloc[4711]` is the listing.
`manifest.json` also lists the numeric, categorical and missing-indicator features, so the drift job reads which test applies to a column instead of restating it.
The seven files take 5.0 MB on disk, the control's replay file 2.5 MB of it.

Working on a stage
------------------

1. Read the contract your stage writes in `schema.py`, and `params.yaml` for the values your stage may not hard-code.
2. Replace the stub body. Keep the module's public functions, because other stages and, later, the API import them: `hash_seller_group`, `assign_split`, `age_years`, `point_metrics`.
   The API image installs only the serving runtime, so a module the API imports may only import what that runtime provides; [Contributing](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/blob/main/CONTRIBUTING.md#dependencies) lists the modules held to it.
   `point_metrics` is not in one yet: `evaluate.py` imports MLflow through `tracking.py`, so it has to move before the API can use it.
3. If your stage changes a column's type or replaces a column with something derived from it, say so on the schema rather than editing `schema.py`: `schema.with_dtype("weight_kg", "float64")` for a parsed column, `schema.drop([...]).extend([...])` for the equipment multi-hot columns. That keeps the change inside your module.
4. Every stage takes its parameters file as an argument, so a test can vary a parameter without patching anything.
5. Add tests against the fixture: a module of its own once the stage is more than a stub, as `preprocess` has `tests/test_preprocess.py`, otherwise `tests/test_data.py` or `tests/test_model.py`. Mark the requirement IDs a test verifies with `@pytest.mark.req("NFR-08")`.
6. Run `make lint`, `make test` and `dvc repro`, then commit `dvc.lock` and run `dvc push`. `dvc repro` runs on the real snapshot, so run `dvc pull` first and the stages your change does not touch stay up to date; a stage you do touch pays the budget above. Set `download.source` to `synthetic` while iterating if you have no credentials, and set it back before you commit a lock, because a lock built from the stand-in is not the one the project ships.

Step 6 holds for every pull request that changes a file a stage lists under `deps`, not only for one that works on a stage, and even when the edit touches only comments: `dvc.lock` records each dependency by its hash, so the stage is stale until `dvc repro` re-runs it.
CI's `Pipeline lock (dvc.lock)` job reports such stale stages, with the dependency or parameter that changed, in its job summary and as a warning on the pull request, on every pull request and every push to `main`, without blocking the merge; `uv run python -m tools.stale_lock` runs the same check locally.
`recommenditos/config.py` and `recommenditos/schema.py` are dependencies of every stage.

Before a single-stage `dvc repro <stage>` in a fresh clone or worktree, run `dvc pull --with-deps <stage>`, or a plain `dvc pull`.
`dvc pull <stage>` restores only that stage's outputs, and `dvc repro <stage>` then reruns every stage before it whose outputs are missing from the workspace, unless DVC's run cache holds that exact run.
Most of those reruns write the same bytes and leave `dvc.lock` as it was, `validate-data` included since [#289](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/289).
`configure_gx` does not: it rebuilds `gx/` with fresh ids, which rewrites its own hash and, through `gx/`, `validate-data`'s.
Neither do `train`, `evaluate` and `compare-energy`, which record the run and not only its result (see [Running it](#running-it)).
A lock line that moved in a pull request with no data change behind it is such a rerun: pull the stage's outputs and put the line back.
Repro-ing the stage restores the old line only under the pyarrow that built the committed lock, which is the one `uv.lock` pins as long as every pyarrow bump comes with a forced retrain (see Known gaps).

When several such pull requests are in flight, they may merge without the re-run if one pull request re-runs the pipeline and commits `dvc.lock` after the last of them has merged; each of them says that the lock is stale until then.
None of them merges while a tracked re-run is in flight, or that run's lock is stale when it lands; if one does, the run is repeated on the merged `main`.
A new stage writes its outputs outside any directory that other stages depend on as a whole: `evaluate` and `compare-energy` depend on all of `models/`, so one new file there makes both stale.

`dvc.yaml` is hand-edited on purpose.
`dvc stage add` rewrites the whole file, re-indents every list and line-wraps long commands, which would destroy the comments that explain why each stage is wired the way it is.

Known gaps
----------

- A stage's `deps` and `params` cannot be conditional, so `download` declares both sources' inputs whichever one is selected. Under `download.source: zenodo`, editing `recommenditos/data/synthetic.py` or `download.rows` therefore reruns the stage as a 25-second re-read of the cached CSV that produces an identical Parquet. Dropping either would be worse, because a synthetic run would then not notice that its own generator or row count changed.
- The fixture's make distribution is the real one, but scaled down: at 2,000 rows only three makes clear the 300-listing support threshold, and at 20,000 rows seven do. A test about supported makes should set the threshold it wants rather than relying on the project's.
- Neither source's output is byte-stable across a toolchain bump, so `dvc.lock` is only reproducible within one.
  The project's own source, `zenodo`, is pinned hard on the input and not all the way on the output: `download.md5` pins the *input* CSV, while every Parquet file a stage writes embeds the pyarrow version (`created_by`), so a pyarrow bump changes the output hashes and invalidates the lock for everyone even though the data is identical.
  pyarrow is not a DVC dependency, so neither `dvc status` nor CI's `Pipeline lock (dvc.lock)` check sees the change, and a plain run of the Retrain workflow finds nothing stale: a pyarrow bump in `uv.lock` needs a forced run of the Retrain workflow and its promotion, or the next stage that a `dvc repro` reruns for any other reason writes equal tables with new hashes and makes every stage after it stale.
  The bump to 26.0.1 of [#329](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/329) was settled that way ([#348](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/348)): every Parquet output changed its hash and none its table (`Table.equals`), and every metric stayed the same.
  A pandas bump alone no longer changes the bytes: `write_parquet` in `recommenditos/pipeline.py`, which every stage and `b0`'s `lookup.parquet` go through, drops the `pandas` metadata that `DataFrame.to_parquet` stores, because it records the pandas version that wrote the file, so the pandas version no longer reaches the file.
  A pandas release that changes the Arrow types it hands over (as pandas 3's `str` dtype did) still changes the bytes.
  Nothing needs that metadata to read a file back: the Arrow schema restores `str`, `float64`, `bool`, `datetime64[ns]` and `category` with its levels, and `read_frame` restores the one kind it cannot tell apart, pandas' nullable dtypes such as the extended matrix's `boolean` equipment flags, back to what the contract declares, and only when the file stores the column as that dtype's Arrow type, so a wrongly stored column is still reported by the contract (`tests/test_parquet.py`).
  The `synthetic` source is reproducible within a fixed toolchain too, but it depends on one thing more: NumPy makes no promise that `default_rng` produces the same stream across releases, so a NumPy upgrade changes what it generates.
  Within one toolchain version both writes are byte-stable, which is what NFR-06 is measured against, and `dvc pull` sidesteps the question entirely for everyone who does not rerun the stage.
- `b1`'s fit is CPU-independent on x86-64 CPUs with AVX2 and FMA, and its input is too since [#259](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/259), checked on two AVX-512 runners, an AMD EPYC 9V74 and an Intel Xeon 6975P-C.
  Its fit runs on one BLAS thread (#215), which makes it independent of the core count (issue #113), and on OpenBLAS's Haswell kernel, which makes it independent of the CPU model: `train` and `tune` set `OPENBLAS_CORETYPE=Haswell` before numpy loads, and the laptop and a GitHub runner's AMD EPYC 7763 then fit the same pipeline.
  On the retrain of [#258](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/258) the laptop fitted the AMD EPYC 9V74 runner's `b1` bit for bit from the same feature matrices, pipeline md5 `0c9b37ac...`, at 1, 2, 4 and 8 threads ([model card](model-card.md#determinism)).
  The fit refuses any other kernel, which a process gets when it loaded numpy before the variable was set, when the variable names another kernel and on a non-x86 machine such as a Mac with Apple silicon.
  `RECOMMENDITOS_ANY_OPENBLAS_KERNEL=1` fits anyway, for example in a notebook, with a `b1` that differs from the one `dvc.lock` records.
  The check cannot see a CPU without AVX2: OpenBLAS does not verify that the CPU supports a forced kernel, so such a CPU is forced onto Haswell, passes the check and dies with SIGILL at the first dense BLAS call (forcing SkylakeX on the AVX2-only i5-10210U did the same, exit 132).
  It needs `OPENBLAS_CORETYPE=<a kernel it supports, for example Sandybridge>` together with `RECOMMENDITOS_ANY_OPENBLAS_KERNEL=1`, and its `b1` then differs from the lock.
  On Windows the fixture test of the pin passes in CI; the real snapshot was not fitted there.
  The input was the gap: `preprocess`'s `np.log` returned a `log_price` one unit in the last place different for 2 listings (prices 285,343 and 94,869) on the runner's EPYC 9V74 than on the laptop (numpy 2.5.4 on both).
  The laptop's values are the correctly rounded ones (0.49996 and 0.49998 units in the last place from the exact logarithm, the runner's 0.50004 and 0.50002 on the other side), which glibc's `log` computes: numpy has no float64 `log` kernel below AVX-512 and calls the C library's (`np.log` equals `math.log` on 3 million values, with or without X86_V3), while the runner's AVX-512 kernel rounds these two near-halfway cases the other way.
  So the byte-for-byte reproduction rests on glibc's `log` on Linux x86-64.
  One changed train row is enough to move `b1`: LSQR took 127 iterations instead of 133, its MdAPE moved by about 0.02 percentage points and per-segment shares by up to about 3 points (`within_10pct` of `fuel_category=Others`, 66.67 % to 63.77 %).
  `b0` and both LightGBM variants are unaffected (boosters byte-identical, metrics identical), so the deployed model is the same whichever CPU retrains.
  So `recommenditos/__init__.py`, which runs before any stage module because every stage starts as `python3 -m recommenditos.<module>`, sets `NPY_DISABLE_CPU_FEATURES=X86_V4 AVX512_ICL AVX512_SPR` before numpy loads, and every pipeline process on Linux computes glibc's values, whatever the x86-64 CPU; that covers every other dispatched numpy kernel too, such as the `np.exp` of the models' predictions that `evaluate` scores.
  A value already set wins, and on Windows it stays unset, because numpy's Windows wheel has no AVX-512 kernels to disable.
  Windows does not compute Linux's values even so: without AVX-512 numpy's float64 `log` comes from the C library, and Windows's rounds the 285,343 listing the other way (CI, 2026-11-04), so a `dvc repro` on Windows does not reproduce a Linux lock, and NFR-06's byte-for-byte reproduction is promised on Linux x86-64 only.
  A process that loaded numpy first, such as a notebook or a `reports/analysis/` script that imports pandas before `recommenditos`, still runs the AVX-512 kernels on a CPU that has them, so `preprocess`'s `add_the_target` refuses to compute `log_price` while any of the three targets is on (`check_numpy_kernels`); `RECOMMENDITOS_ANY_NUMPY_KERNEL=1` computes anyway, with a warning, and the test suite sets it for its own process.
  `recommenditos/__init__.py` is a declared dependency of every stage, since the pull request that prepared [#231](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/231)'s forced retrain, so an edit to it makes every stage stale; `tests/test_pipeline.py::test_every_stage_depends_on_the_package_init` keeps it so.
  `tests/test_pipeline.py` starts `preprocess` the way `dvc repro` does and checks that the variable is set at numpy's first import, that it names exactly numpy's AVX-512 targets and the bits of the 2 values, and that the guard refuses a process with the targets on; on a CPU without AVX-512 the bits pass with or without the variable and the refusal of a real stage process is skipped, and CI exercises them only when GitHub's runner lands on an AVX-512 CPU such as the EPYC 9V74 or 9V45 or the Xeon 6975P-C, which a job cannot request.
  The forced retrain of [#303](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/303) on the AVX-512 EPYC 9V74 wrote the laptop's `data/interim/listings.parquet` (md5 `e2808f7f...` under pyarrow 25.0.1), which confirmed the fix of [#287](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/pull/287) for #259.
  The forced retrain of [#348](https://github.com/mlops-2627q1-mds-upc/MLOPS_Recommenditos/issues/348) on an AVX-512 Intel Xeon 6975P-C wrote the same table under pyarrow 26.0.1 and a `b1` whose `pipeline.joblib` is byte-identical to #303's.
