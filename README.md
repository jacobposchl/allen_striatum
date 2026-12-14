# NuCLR striatal cell types and task responses

This repository connects passive-data pretraining, adaptation to one active animal, putative cell-type assignments, and task-event GLM features. The initial active cohort is animal **745502**, with sessions on December 10, 11, and 18, 2024.

The current biological analysis directions and their connections are described in [ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md): cluster–task responses, recorded cell types within functional groups, and anatomical organization. Interesting functional structure is the goal; superiority over simple physiology is not a prerequisite.

## Layout

| Location | Purpose |
| --- | --- |
| `run.py` | One entry point for the workflows below |
| `src/configs/` | Core workflow settings, datasets, cohorts, and model sizes |
| `src/data/` | Shared HDF5 reader, unit/time selection, trial auditing, and sampling views |
| `preprocess/allen_striatum_active/` | [Active Brainsets exporter](preprocess/allen_striatum_active/pipeline.py); raw-source handling stays here |
| `src/models/`, `src/training/` | NuCLR and contrastive training |
| `src/celltypes/` | Cell-type readout, held-out evaluation, and probabilities |
| `src/glm/` | Rich behavioral GLM fitting, cache readers, and local settings |
| `src/embeddings/` | Shared embedding readers, export, and UMAP views |
| `src/experiments/` | Neighbors, clustering, transfer, responses, and neuron tuning; each family keeps its own settings and plots |
| `src/common/` | Checkpoint compatibility, runtime helpers, shared analysis utilities, and plot styling |
| `/home/jposchl/data/processed/allen_striatum/` | Current self-contained active Brainsets recording HDF5 files; outside the repository |
| `results/nuclr/` | Preserved historical runs, checkpoints, embeddings, and plots |
| `results/experiments/` | Outputs from the new workflows |

## Configuration and execution

New analyses use the shared unit-eligibility defaults in
[`src/configs/unit_filters.yaml`](src/configs/unit_filters.yaml): CP and ACB only, SUA and MUA,
`default_qc_behavior == True`, and nonmissing `drift_ptp`. This checks drift availability,
not its magnitude. `src.data.task.selected_units` applies these defaults;
`src.data.unit_filters.unit_filter_mask` supports workflows that already have a
unit table. An analysis can explicitly override them through a `unit_filters`
mapping; `qc_field` selects the QC annotation and defaults to `default_qc_behavior`.
`unit_filters.regions` overrides the shared anatomy selection; an explicit `null`
disables that restriction. An analysis's separate `regions` setting further narrows
the selection. Minimum firing rates remain separate analysis decisions.
`Recording.units` remains the complete source table. Historical direct-reader
scripts and saved results are not automatically migrated or recomputed.

Run `venv/bin/python scripts/analyze_session_population_pca.py` for the separate
PCA spaces configured in `src/configs/session_population_pca.yaml`. Each fit uses
100 ms firing rates from each annotated trial start to end on all audited
responding trials with complete coverage, with each unit centered and scaled
by its across-bin SD. The final partial bin is discarded. All retained bins
have equal weight, so longer trials contribute more observations. There is no
time warping, equal-trial weighting, or extension to the end of a lick bout.
There is no additional firing-rate cutoff; constant columns are excluded because
they carry no PCA variance. CP/ACB is an explicit analysis-specific region filter.
All conditions share each session's axes. Choice-bout annotations use the existing
0.5 s interlick-gap definition; incomplete/shared bouts are not used for duration
colors, but do not exclude otherwise eligible trials from PCA. Event markers
appear only when they fall within retained trial bins. Plots are exploratory fits
to all eligible responding trials, not held-out prediction results. Each session's
four-panel plot shows actual trial paths near the 20th, 50th, and 80th percentiles
of bout duration within each choice/outcome condition; no averaged or stretched
trajectory is substituted. The overview shows one trial near each condition's
median duration. Complete coordinates for every trial are saved with offsets
that identify the variable-length sequences, all PCA components, and bin times.
Outputs, resolved filters, selection audits, variance fractions, loadings, and
cached coordinates are saved under `results/experiments/session_population_pca_trial_bounds/`.
Earlier cue-window results remain in `results/experiments/session_population_pca/`
as historical outputs; they are not inputs to the annotated-trial fits.

Use the repository's `venv/bin/python`. Dependencies are listed in `requirements.txt`. Run the commands from the repository root; relative data/output paths also resolve there.

```bash
venv/bin/python run.py --help
venv/bin/python run.py pretrain --show-config
venv/bin/python run.py finetune model=nuclr_48 --show-config
```

`--show-config` only resolves settings. The entry point rejects preparation, fitting, inference, and new UMAP computation on PARC login hosts. Run those operations inside an allocation you have already obtained; this repository never requests an allocation. Redrawing a saved coordinate table is allowed on a login host.

The defaults use all passive sessions and a 128-dimensional NuCLR model. Edit `src/configs/cohort/active_745502.yaml` to change the active sessions, or add another cohort file. `data=active`, `cohort=active_745502`, and `model=nuclr_48` select the corresponding config groups. Other settings use `key=value` overrides. Set worker/thread counts to match your allocation.

Analysis settings live in `src/experiments/<family>/configs/` and `src/glm/configs/`. Commands and short `--config` names resolve these locations automatically. `--config /path/to/settings.yaml` also accepts a saved or custom configuration. The old `glm` and `compare` commands have been removed; use `glm_pilot`, `glm_cache`, or the focused response/tuning workflows for their respective models.

## Export recordings and train

The optional [lick-bout input extension](docs/NUCLR_BOUT_EVENTS.md) adds observed
onset/offset channels to NuCLR. Its separate runner is
`scripts/train_nuclr_bout_events.py`; existing presets remain spike-only.

On your existing compute allocation:

```bash
python preprocess/allen_striatum_active/pipeline.py export \
  --raw-root /home/jposchl/data/raw/dynamic_foraging_raw \
  --output /home/jposchl/data/processed/allen_striatum --workers 2
venv/bin/python run.py pretrain
```

Run preprocessing in an environment containing the pinned dependencies declared in the exporter's Brainsets pipeline header; the analysis-only `venv` need not contain them. Extract the checksum-verified `.tar` deliveries into their session directories before exporting. Export active recordings once with schema **3.0.0**. Existing processed passive Brainsets recordings go in `data/processed/passive/`. Runtime reads the HDF5 files directly; there is no secondary preparation command, spike binary, or CSV/NumPy recording cache. Archived schema 2.1.0 files remain readable.

The exporter writes scientific arrays directly, with lossless LZF compression and no embedded raw NWB archive. It retains all units and spikes, trial fields, annotations, waveform means/SDs, electrode geometry, stimulation-train parameters, and available measurements. Source `default_qc` and derived pre-opto QC remain distinct. Provenance records raw identity, package/code versions, per-array checksums, and explicit timing corrections. The supplied `all_tagged_units_stats.csv` remains a separate analysis table, referenced by checksum; it never filters the exported units.

December 12/13 use the supplied combined `experiment1_recording` identities and preserve their acquisition gaps in `intervals/recording`. Their reversed optotagging bounds are replaced using observed stimulation onset and neural coverage end. Neural coverage never expands to fit cameras or LFP. Camera streams with unresolved timing coverage remain stored but unavailable; backward jumps disable only affected domain views. LFP with an unaligned clock is represented by unavailable metadata rather than reconstructed. Valid partial signals retain explicit coverage intervals. No raw timestamps are shifted. Early outcome times are preserved and flagged; default task eligibility excludes flagged trials.

Source cue/reward columns are mapped to the existing analysis names (`goCue_start_time`, `rewarded_historyL`, `rewarded_historyR`) after checking reward consistency. Every export verifies copied arrays against raw Zarr, canonical spikes/events/trials, domain views, and runtime loading before publishing the `.h5`. `export_report.csv` records results. To repeat the independent checks, run `python preprocess/allen_striatum_active/pipeline.py validate --output /home/jposchl/data/processed/allen_striatum`; this requires the extracted raw sources at their recorded paths. Routine analysis needs only the `.h5` files.

Continuous signals have separate `baseline`, `behavior`, `optotagging`, and `pre_opto` views under `signal_domains`, with domain-specific availability and timestamp quality metadata. `Recording.signal(name, domain="behavior")` returns matching measurements and timestamps on the original source clock; `signal_quality` exposes defects even for unavailable domains. The default `full` view preserves the complete signal and rejects invalid timestamps. Same-file HDF5 virtual datasets avoid duplicating measurements and remain portable when a recording file is moved. A timestamp reversal marks every domain intersecting its time span unavailable; unassignable timestamps or mismatched array lengths remain conservatively unavailable. Behavioral task analyses explicitly read the behavior view.

Selection happens when opening a recording. Active options include `data.domain=pre_opto`, `data.buffer_s`, `data.qc=none|default|pre_opto`, tip-site, sorting, and region filters. Passive defaults use declared prestimulus intervals, exclude stimulation, and preserve gaps. Embedding exports include physiology features calculated over the selected intervals. CSV/NPZ files under results remain derived analysis artifacts, never substitutes for source recordings.

The new annotated-session pilot uses `venv/bin/python run.py pretrain --config pretrain_new_sessions_pilot`: ten epochs from scratch, behavior-only 3.5-second windows, 20-ms bins, 128-dimensional embeddings, and SUA/MUA units with non-missing `drift_ptp`, without default QC or region filtering. The optional `data.require_drift_ptp` selection checks availability, not drift magnitude. After training, run `venv/bin/python scripts/analyze_nuclr_identity_pilot.py /path/to/ckpt/epoch_0010.pt`. It compares the initial and trained encoders on 128 evenly spaced windows per session, saves neuron-mean embeddings and UMAP figures, and measures animal/session neighbor agreement in the original embedding space. Animal agreement is also measured with same-session neighbors excluded. These are descriptive training-cohort diagnostics, not held-out generalization results.

For workstation use, transfer the processed HDF5 directories and any checkpoints/results you need. Set `data.root` for training/export, or `recording_root` for recording-based analyses. Recording IDs use `animal/session/recording`; `NUCLR_ACTIVE_H5_ROOT` and `NUCLR_PASSIVE_H5_ROOT` supply default roots for ID-based access. Raw inputs are needed only to regenerate active exports.

Pretraining prints its run directory and saves `checkpoint.pt` and `embeddings/`. Set the following paths to the actual run outputs before continuing:

```bash
PASSIVE_CHECKPOINT=/absolute/path/to/passive/run/checkpoint.pt
venv/bin/python run.py finetune checkpoint="$PASSIVE_CHECKPOINT"
```

Fine-tuning initializes model weights and starts a fresh optimizer/run on the active cohort. Use `resume=/absolute/path/to/checkpoint.pt` to continue an interrupted run instead. Model dimensions and temporal settings must match the source checkpoint; select `model=nuclr_48` when adapting an existing 48-dimensional model. A 48-dimensional checkpoint cannot initialize a 128-dimensional model directly.

### Static identity and dynamic population forecasting

For **trial reconstruction with fixed session identities and state geometry**, run:

```bash
venv/bin/python scripts/train_trial_reconstruction.py
```

`src/configs/trial_reconstruction_geometry.yaml` controls this separate experiment.
It averages the existing checkpoint's NuCLR neuron embeddings over uniformly sampled
one-second behavioral windows and freezes one vector per unit. A new encoder uses
those identity vectors and the complete cue −1 to +1 s activity to produce one 32D
state per trial. A decoder reconstructs 20-ms spike counts using only the fixed
identity and dynamic state. All eligible trials in the same four CP/ACB SUA/MUA
sessions are fitted; this is an autoencoder, not a held-out forecasting experiment.
After one warm-up epoch, a detached state-substitution cost ranks dynamic distances:
states that preserve reconstruction should be closer than states that worsen it.
The saved `training.csv` reports geometry activation, triplet counts, and ranking
accuracy; the checkpoint also records a verified gradient into the state encoder.
Outputs include frozen identities, trial latents, reconstruction controls, and PNG
diagnostics under `results/experiments/trial_reconstruction/`. Use a new `output=...`
for another run. The original forecasting baseline below omits this auxiliary;
the separate forecasting geometry configuration now adds it using future targets.

For the extension with an **8D neuron-by-trial state and a 32D population state**:

```bash
venv/bin/python scripts/train_local_trial_reconstruction.py
```

`src/configs/local_trial_reconstruction.yaml` points to the completed reconstruction
run whose exact trial counts and frozen identities are reused. The local encoder
retains each neuron's temporal features before cross-neuron attention and conditions
them on neuron identity and population state. Both codes enter reconstruction. The
population and same-neuron local geometries have separate detached substitution-harm
objectives, enabled after epoch one. Same-session batches ensure local comparisons
refer to the same recorded neuron; all four sessions contribute every epoch.
No extra penalty forces population usage. Evaluation saves both types of latents,
compares reconstruction with the prior model, and substitutes mean or other-trial
codes to measure each pathway's contribution. Population controls also recompute
the local code's context conditioning. Outputs are saved in a separate run directory;
the original checkpoint and results are retained as the comparison baseline.

The next experiment replaces trial-varying local codes with **one learned static
8D response code per neuron**:

```bash
venv/bin/python scripts/train_static_neuron_reconstruction.py
```

`src/configs/static_neuron_reconstruction.yaml` reuses the same prepared data and
fixed NuCLR identities. Each learned code is shared across every trial for that
recorded neuron. Identity and code set a baseline response and modulate population
features; only population state can change the reconstruction across trials.
Separate substitution-harm objectives shape population state and the derived
neuron-specific response coordinates. The latter are computed from static codes
and population state, with no local-activity shortcut. Checkpoints include the
neuron-to-code mapping, and exports include static codes, population latents, and
derived response latents. Evaluation compares both previous models and tests
population mean/swap controls and static-code substitutions.

To test whether that frozen population state retains trial-specific response
information that its trained decoder does not use:

```bash
venv/bin/python scripts/analyze_latent_information.py
```

`src/configs/latent_information.yaml` configures linear and nonlinear per-neuron
readouts, including PCA-whitened features to inspect small-variance directions.
The analysis separates trial mean rate, temporal shape, and spike-time centroid;
controls use population rate, recording time, population temporal profiles, and
the preceding model's neuron-local codes. Five outer and three inner readout folds
select regularization, and shuffled trial alignments calibrate fitting effects.
The neural encoder remains frozen and was fitted to all these trials, so these
are descriptive reconstruction diagnostics rather than held-out encoder tests.
Fitted-trial results, readout-fold results, per-neuron tables, and PNG figures are
saved separately under `results/experiments/trial_reconstruction/`.

`scripts/train_population_forecast.py` adapts the population forecasting model from
`nuclr-neuron-matching`: a 128-dimensional per-neuron identity projection from an
earlier window and a shared 32-dimensional state from the current population
predict future spike counts. Training combines the existing symmetric NuCLR loss
with exact Poisson NLL. The default ten-epoch shared model uses a **one-second
context, 20-ms bins, 100-ms temporal tokens, and a 200-ms forecast**.

```bash
venv/bin/python scripts/train_population_forecast.py
venv/bin/python scripts/train_population_forecast.py --evaluate-only \
  results/experiments/population_forecast/all_sessions_sua_mua_1s_200ms_10epochs
```

Settings are in `src/configs/population_forecast_all_sessions.yaml`; `key=value`
overrides are supported. Use a new `output=...` for each training run. Every HDF5
recording under `recording_root` is inventoried. Single units **and multi-units**
with confirmed CP/ACB labels are included; noise and unknown anatomy are excluded.
April 8, 2025 is explicitly excluded. The current eligible cohort contains 1,134
units from December 10, March 31, April 2, and April 9. `recordings.csv` records
inclusion and exclusion reasons, including missing anatomy for December 18.

To train the same forecasting architecture with **functional population-state geometry**:

```bash
venv/bin/python scripts/train_population_forecast.py --config src/configs/population_forecast_geometry.yaml
venv/bin/python scripts/analyze_forecast_geometry.py
venv/bin/python scripts/plot_forecast_geometry_umaps.py
venv/bin/python scripts/compare_forecast_neighbors.py
```

This fresh ten-epoch run retains one-second NuCLR neuron embeddings and a 32D
population state, with no neuron-local latent branch. Epoch 1 warms up the forecast;
epochs 2–10 add a weight-0.1 ranking loss on dynamic-state distances. Detached
scores measure the increase in future Poisson NLL when replacing only the
population state, keeping query identities and future targets fixed. Lower-harm
substitutes should be nearer in Euclidean distance. Training verifies the exact
baseline cohort and records a nonzero geometry gradient into the state encoder.
The audit compares both checkpoints on identical held-out windows. New continuous,
valid-trial-only, and pooled/per-session cue UMAPs use Euclidean distance and are
saved under `all_sessions_sua_mua_1s_200ms_geometry_10epochs/`; the baseline remains
unchanged. Geometry comparisons are within recordings, as are training batches.

The neighbor comparison uses identical valid cue-centered trials from both models,
with neighbors restricted to the same recording. It measures choice, outcome, and
four-way label agreement relative to each query's eligible-pool chance, using both
Euclidean and cosine distances on the original 64D states. Settings in
`src/configs/forecast_neighbor_comparison.yaml` specify neighbor counts, temporal
exclusions, and paired query-block bootstrap intervals. Outputs under the new run's
`neighbor_comparison/` include session results, equal-session summaries, paired
model differences, time-only controls, circular-shift controls, and PNG figures.
These are descriptive all-trial analyses; bootstrap intervals condition on the
observed recordings and reference neighborhoods.

Each recording is divided into ten chronological blocks, each split 60/20/20 for
encoder training, linear-readout fitting, and testing. Ten-second gaps separate
all adjacent partitions, including boundaries between blocks. A complete context
and forecast must stay in one segment; identity references precede their context
and use training activity only. Behavior labels never enter encoder training.
The finer block layout was chosen before fitting to ensure both choice classes
occur in each session's readout and test partitions. Training batches remain
within recordings and are shuffled across the cohort; each epoch samples the full
retained training period at one-context strides, so longer recordings contribute
more examples. All runs start from scratch in float32.

Outputs include the final checkpoint and resolved config, cohort inventory,
training metrics, and per-recording unit/trial/split audits, features, predictions,
forecast controls, and PNG figures under `recordings/<id>/`. Readouts and their
scalers are fitted separately per recording; root-level summaries weight sessions
equally. Choice windows use the shared task audit and end causally relative to the
matched choice lick. Controls include untrained dynamics, firing rates, trial
history/time, and shifted dynamic states. The short-context forecast also includes
a rate estimate shrunk toward each neuron's training mean using a configurable
200-ms prior. No test activity enters that prior.

Readout confidence intervals resample complete held-out temporal segments.
Circular label shifts remain exploratory, without multiplicity correction.
This tests held-out times in training sessions, not unseen-session or animal
transfer. Four sessions from two animals are not four independent animals.
Evaluation checks the saved cohort and source identities. The earlier single-unit,
single-session configuration and checkpoint remain usable via
`--config src/configs/population_forecast_pilot.yaml` and `--evaluate-only`.

`venv/bin/python scripts/plot_dynamic_latent_umap.py` makes the December 10 dynamic
state UMAP from this checkpoint. Settings are in `src/configs/dynamic_latent_umap.yaml`.
It samples one-second contexts every 100 ms throughout the behavioral period and
fits one cosine UMAP on the raw 32-dimensional states. The same coordinates are
colored by relative behavioral time, trial choice, and reward outcome. Trial
colors cover go cue through trial end; waiting is background, and invalid or
no-response trials are labeled separately. These are retrospective whole-trial
labels, not instantaneous choice/reward events. PNG figures, reusable coordinates,
and cached states are saved under the run's `dynamic_umap/dec10/` directory.
Pass `--refine-from <saved-umap-directory>` to the same script to color that map
by mean firing rate across the selected units and fit a new UMAP using only valid
choice/outcome trial windows. Results go in `rate_and_trial_only/`: the rate map
keeps the original coordinates, while the choice and reward panels share the new
filtered fit. Rates use the same preceding context as the dynamic state, in Hz per
unit, including silent units. Background and invalid/no-response windows are
removed before fitting the trial-only map.

`venv/bin/python scripts/analyze_cue_trial_latents.py` creates one December 10 point
per valid trial from the second before and second after its cue. It concatenates
the two 32D dynamic states, preserving their temporal order, and bins the original
spikes exactly relative to the cue. Settings are in `src/configs/cue_trial_latents.yaml`.
One label-free UMAP of all valid 64D trial vectors is colored by choice, reward,
and the four joint labels. Logistic probes use the original features, with scaling
and fitting restricted to the saved `probe` time segments and scoring restricted
to `test` segments. A complete two-second window must lie within its assigned
segment. Controls use matched untrained states and time/previous-trial history.
Outputs include saved readouts, features, class counts, predictions, confusion
matrices, block-bootstrap intervals, and PNG figures. Post-cue activity includes
the choice and outcome; this is observed-behavior decoding. Four-way classification
does not by itself establish a statistical interaction between choice and reward.

`venv/bin/python scripts/plot_pooled_cue_trial_umap.py` pools the same cue-centered
64D trial states across all eligible recordings in the shared checkpoint. Settings
are in `src/configs/pooled_cue_trial_umap.yaml`. It verifies source and unit identities,
uses confirmed CP/ACB single and multi-units, excludes April 8, and includes April 9.
One label-free cosine UMAP is fitted jointly to all trials, with no session
centering or subsampling. Three panels share coordinates and show choice, reward,
and the four joint labels. Outputs under `cue_trial_latents/all_sessions/` include
PNG figures, coordinates with unique recording/trial keys, a session summary,
and cached 64D states. These descriptive maps include encoder-training trials;
session and animal differences can also contribute to the pooled geometry.

Add `--color-by-identity` to the pooled-UMAP command to recolor the saved
coordinates by recording session and animal without extracting states or refitting
UMAP. This also saves session counts on either side of the largest horizontal
gap in the displayed map; those groups are descriptive map regions, not choice
labels or a fitted clustering model.

Use `--rate-and-anatomy` after the identity recoloring to color the same pooled
coordinates by firing rate and compare CP/ACB composition. Rates count original
spikes in each trial’s two-second cue window and divide by duration and the
number of selected units, including silent units and SUA/MUA. Results under
`rate_anatomy/` include the rate-colored map, session comparison figure, regional
counts stratified by sorting type, regional rates, and labeled coordinates.
Anatomy summaries assign sessions to their majority map group and count each
recorded unit once; firing-rate group summaries use actual trial positions.
These are descriptive checks across four sessions, not causal explanations of
the embedding geometry.

`venv/bin/python scripts/analyze_cue_geometry.py` investigates apparent holes in
the saved December 10 trial UMAP. `src/configs/cue_geometry.yaml` specifies the
cached trial/continuous states, rate table, projection variants, and reference
replicates. Outputs under `cue_trial_latents/dec10/geometry_diagnostics/` include
seed/parameter sensitivity, pre/post PCA and UMAP comparisons, time/rate/lick
colorings, and Vietoris–Rips H1 persistence in original normalized-state distance.
Gaussian and independently shuffled-PC references assess the longest persistence
interval; these are exploratory reference models, not biological significance
tests. A separate balanced cue-to-next-cue analysis samples 20 continuous states
per eligible trial and separates trial-mean, shared-phase, and residual variance.
It preserves the original 32D states and does not force trajectories to close.

The topology packages for this analysis were installed outside the project
environment; recreate them if the temporary directory has been removed:

```bash
venv/bin/python -m pip install --target /tmp/allen_striatum_topology --no-deps ripser==0.6.15 persim==0.4.1 deprecated hopcroftkarp wrapt
```

`venv/bin/python scripts/plot_cue_reward_colors.py` reuses those exact trial UMAP
coordinates and writes two PNG panels plus a labeled coordinate table under
`reward_colors/`. History is the reward count in the preceding ten original
trials, excluding the current trial. All ten must have valid choice/outcome
records; incomplete histories and histories containing invalid/no-response trials
are gray. The prediction-error proxy is current reward (0/1) minus that past-ten
reward fraction; its absolute value highlights large deviations. This estimates
neither subjective expectation nor a fitted learning model. Separate panels show
the recorded left, right, and chosen-spout reward probabilities. Because the task
uses baiting, programmed probability need not equal current reward availability.

`venv/bin/python scripts/probe_cue_reward_latents.py` fits ridge-regression probes
for all six reward-color targets using saved original trial features. Settings
are in `src/configs/cue_reward_probes.yaml`. Scaling and penalty selection use
only the probe-fit partition, with leave-one-temporal-segment-out validation;
the test partition is used only for evaluation. Missing histories are excluded
per target. Controls use untrained states, time/previous-trial history, and the
fit-set target mean. Outputs under `reward_colors/linear_probes/` include R²,
MAE, RMSE, paired test-segment bootstrap intervals, predictions, fitted models,
regularization scores, and PNG figures. Intervals are pointwise and conditional
on fitted readouts; overlapping histories and task blocks remain temporally
dependent. Reward count and fraction have identical R² because they differ only
by scale. These are continuous regressions, not classification accuracies.

`venv/bin/python scripts/analyze_cue_reward_neighbors.py` measures local grouping
for previous-ten reward count and left/right/chosen-spout probabilities. Settings
are in `src/configs/cue_reward_neighbors.yaml`; results go under
`reward_colors/nearest_neighbors/`. It uses cosine neighbors in the original
64D states, Euclidean neighbors in the saved UMAP, and untrained/time controls.
The primary setting is 10 neighbors, with 5/20/30-neighbor sensitivity checks.
Probability agreement requires an exact match; reward counts primarily match
within one reward, with exact-count results also saved. Enrichment divides mean
neighbor agreement by the expected agreement from uniformly sampled eligible
references, so chance is 1. Self-neighbors are always excluded; a separate check
excludes neighbors within ten original trials. Full-cohort and test-query /
probe-reference results are separate; the UMAP remains descriptive because it
was fit on all trials. Outputs include per-label summaries and exact neighbor
identities. Query-block bootstrap intervals describe sampling uncertainty;
circular label shifts preserve runs in target-valid trial order and provide an
exploratory temporal null, with BH correction across primary-k comparisons.

To apply the identical neighbor analysis to choice, reward outcome, and the four
choice–reward combinations, run:

```bash
venv/bin/python scripts/analyze_cue_reward_neighbors.py --config src/configs/cue_choice_reward_neighbors.yaml
```

These categorical targets use exact matches and the original saved 523-trial
cohort. Results are saved separately under `choice_reward_neighbors/`, including
named per-class summaries. The held-out analysis uses 88 test queries and 89
probe-fit reference trials. Temporal-shift p-values are corrected across the 48
primary-k comparisons in this run; joint-label enrichment does not establish a
statistical interaction between choice and reward.

### Sequential training pipeline

`venv/bin/python run.py training_pipeline` runs passive pretraining, active fine-tuning, and final embedding exports inside an existing allocation. Both processed HDF5 directories must already exist. The pipeline does not preprocess raw data or request resources.

Settings are in `src/configs/training_pipeline.yaml`, `pretrain_b200.yaml`, and `finetune_b200.yaml`. The default is 128 dimensions, 50 passive epochs with checkpoints every five epochs, followed by ten epochs on animal 745502 with checkpoints every epoch. Both stages save their final epoch. Data and cohort selections come from the training configs. Checkpoint cadence controls saved model/optimizer states, not repeated embedding exports. Training duration has not been benchmarked.

Each invocation creates a separate directory under `results/experiments/passive_to_active_b200/`, containing `pipeline.json`, resolved stage configs, stage logs, training directories, checkpoints, and embeddings. Fine-tuning receives the completed pretraining checkpoint explicitly. After both stages finish, the pipeline exports active and passive recordings using each final encoder; this supports before/after cell-type readouts in consistent embedding spaces. Cell-type readout fitting is a separate analysis.

Each invocation starts a new pipeline. Saved HDF5-based checkpoints support individual-stage resumption via `resume=...`; a failed export can be rerun independently using its saved config. An abrupt scheduler termination can leave the pipeline status marked running; consult the scheduler state and stage logs in that case.

## Assign putative cell types

After fine-tuning, re-encode the labeled passive neurons with the adapted encoder. Fit the readout in that encoder's space, then apply it to the active embeddings from the same checkpoint:

```bash
ACTIVE_RUN=/absolute/path/to/active/finetuning/run
venv/bin/python run.py export --config export_passive \
  checkpoint="$ACTIVE_RUN/checkpoint.pt" \
  output=results/experiments/active_745502/passive_readout_embeddings

venv/bin/python run.py celltypes \
  embeddings=results/experiments/active_745502/passive_readout_embeddings

venv/bin/python run.py celltypes action=predict \
  embeddings="$ACTIVE_RUN/embeddings" \
  classifier=results/experiments/active_745502/celltypes/classifier.npz \
  cohort=active_745502
```

The default readout uses labeled ChAT cells versus D1/D2 cells grouped as MSN. Unmapped labels are excluded from fitting; untagged cells are never used as confirmed negatives. Predictions are probabilities within these configured classes, not a complete taxonomy. Their probabilities are uncalibrated and class-balanced; `p_ChAT >= 0.8` is an exploratory candidate threshold, not confirmation of identity.

Evaluation leaves out sessions by default (`holdout=animal` is also available), with preprocessing fitted only on the training partition. It compares embeddings against rate, waveform, and ISI features, records unavailable baseline features and skipped folds, and provides comparison metrics on the same scored neurons. This evaluates readout transfer: it does not claim the self-supervised encoder was trained without those sessions. If a training fold lacks a configured class, that fold is skipped and reported.

The same steps can evaluate the passive pretrained encoder before adaptation. Use a separate output directory for each encoder/readout experiment. Embedding-based prediction checks that source and target exports use the same checkpoint. Each fit and prediction saves its settings and provenance. Baseline metadata comes from the embedding export; re-export to obtain features absent from historical exports.

## Fit and compare task responses

The December 10 behavior-only pilot retains full response curves without using embeddings:

```bash
# Run only inside an existing CPU allocation (six CPUs by default).
venv/bin/python run.py glm_pilot
```

Its configuration is `src/glm/configs/glm_pilot.yaml`. It fits striatal SUA and MUA separately at the unit level, excludes noise, and includes cue, factorial choice/outcome, side-specific licking, movement, reward probabilities, recent trial history, and smooth drift. Three folds hold out blocks of trials, with gaps at split boundaries and training-only regularization selection. Choice and outcome share a timing anchor in this session; their contrasts are conditional associations. Drop-group models reuse the full model's selected penalty. Fold spread and positive predictive gains are descriptive reliability measures, not confidence intervals or significance tests.

`venv/bin/python run.py cluster_glm` compares the saved December 10 embedding communities with complete rich-pilot GLM fits, using `src/experiments/clustering/configs/cluster_glm.yaml`. It joins original unit identities, preserves the original cluster colors/names, and saves full curve summaries, held-out feature gains, inclusion audits, and quality-filtered sensitivity plots. Exploratory rank-outcome comparisons adjust for rate, availability, depth, sorting, recorded cell labels and source QC. They describe associations within this recording, not independent prediction or evidence of discrete cell types. Run on an existing CPU allocation; no GLMs or embeddings are refitted.

### Full-recording GLM cache

`venv/bin/python run.py glm_cache` uses `src/glm/configs/glm_cache.yaml` to inventory active Brainsets HDF5 recordings and fit eligible striatal units on an existing CPU allocation. It never allocates a node. Results resume per unit under `results/experiments/glm/active_cache_h5_v2` with source and model identity checks. Final coefficients use every eligible behavioral bin, including bins excluded only by cross-validation split guards. Invalid trials, missing tracking intervals when movement is modeled, and optotagging periods remain excluded.

The root contains `recordings.csv` (coverage and blockers), `unit_index.csv` (filterable unit metadata and paths), `coefficients.csv` (final coefficients only), `reliability.csv` (held-out validation only), and `schema.json` (model identity and interpretation). Individual recordings live under `recordings/<animal>/<session>/<recording>/`, containing `prepared/`, `final/unit_XXXX.npz` plus fit metadata, `validation/units/unit_XXXX.npz` plus validation audits, and `basis.npz`. Final files contain one coefficient vector/intercept and the reconstructed event, probability, history, and available movement curves. Validation files retain three separate coefficient vectors and out-of-fold predictions. Missing-movement models have an explicit `without_movement` variant; their task effects are not movement-adjusted. Missing events are recorded as unavailable, never replaced by zero events. With `allow_missing_anatomy=true`, recordings lacking region annotations retain non-noise units with region explicitly unknown; they must not be assumed to be confirmed striatal units. Annotated recordings remain restricted to ACB/CP. Trials whose recorded reward delivery differs from expected outcome timing by more than 20 ms, and the immediately following history-affected trials, are excluded and recorded. Nonconverged and insufficient-spike fits remain in the index with explicit status.

For downstream analysis, `src.glm.results.select_units` filters the index by animal, session, recording, label, sorting and QC. `load_unit` returns the final model, basis definitions and reliability; validation coefficients are loaded only with `validation=True`. Both default to converged final fits. The coefficients table has one row per global unit ID × feature × basis index, including an intercept row. Coefficients and curves are conditional log-rate effects, not spike counts or coefficient confidence scores. The full-data penalty is selected from pooled inner-validation losses; sparse units without usable tuning use the strongest configured penalty and are explicitly flagged.

`venv/bin/python run.py cluster_glm_cache` compares the existing Sep 12 recording clusters with this cache on an existing CPU allocation. Configuration is in `src/experiments/clustering/configs/cluster_glm_cache.yaml`; outputs are under `results/experiments/cluster_glm/sep12_active_cache_h5_v2`. It writes `recording_availability.csv` into both the GLM cache and comparison output, with independent flags for trials, licking, rewards, movement, anatomy, units, and GLM completion. Use these flags rather than the single primary blocker in `recordings.csv` when conditions overlap. The comparison preserves local cluster identities, uses final kernels, and requires three converged validation folds for held-out feature comparisons. Tables include rate/quality and spike-feature controls, SUA/QC sensitivity checks, and exploratory multiplicity-adjusted associations across recordings. Cluster identities are not aligned between recordings, and these unit-level tests do not establish independent animal-level replication.

`venv/bin/python run.py cluster_task_responses` examines observed spikes and saved held-out predictions around cues, licking-bout onset/offset, and rewarded/unrewarded choices. Its configuration selects March 31 C1/C6 and December 10 C1/C2/C5. It saves equal-bout phase summaries, individual single-unit galleries, fold sign consistency, and matching audits under `results/experiments/cluster_task_responses/sep12_march31_dec10`. Event windows must be entirely eligible and belong to one held-out fold, with identical events across units. Population curves normalize each unit's local rate change by its session mean; raw-Hz curves are retained separately. December 10 also retains model predictions with movement fixed at zero speed. Matches require identical sorting and region plus explicit physiology calipers; unmatched units remain unmatched. These are exploratory comparisons within the recordings used for cluster discovery, not independent cluster validation. Run on an existing CPU allocation; no GLMs or embeddings are refitted.

Results are saved under `results/experiments/glm/745502_2024-12-10_pilot_h5`: `index.html` browses each unit's curves and observed versus held-out predictions; `curves/` retains every fold's curves; `reliability.csv` and `fold_metrics.csv` retain validation measures. `units.csv` preserves source cell-type labels, sorting quality, and anatomy. Fits resume per unit, with configuration and source checks. `stage=plot` redraws completed fits.

## View embeddings

For an observed-spike population overview before interpreting embedding or GLM structure, run `run.py population_psth` inside an existing CPU allocation. The default December 10 analysis uses all raw SUA/MUA units across all recorded regions, groups rows by region, and sorts by stored probe depth. It bins original timestamps at 50 ms around the go cue, then saves raw firing-rate and baseline-relative heatmaps with recorded D1/D2 annotations. Settings are in `src/experiments/responses/configs/population_psth.yaml`; outputs are in `results/experiments/active_function/population_psth_dec10/`. The saved chronological `trial_counts.npy`, `units.csv`, and `trials.csv` support later individual-unit trial heatmaps. This does not fit a GLM or restrict units to those with embeddings.

`run.py region_peak_timing` uses that saved population cache to overlay CP and ACB peak-time densities in the first second after the go cue. It saves an all-unit view, a view of firing increases supported in separate trial folds, and a single-unit sensitivity view. Each unit has equal weight; both regions use the same density bandwidth and unit-area normalization. Peak timing is distinct from response onset. Settings are in `src/experiments/responses/configs/region_peak_timing.yaml`; per-unit results, regional summaries, and figures are saved under `results/experiments/active_function/region_peak_timing_dec10/`. Run inside an existing CPU allocation.

For the simple peak-time comparison with finer bins, `run.py region_peak_timing --config region_peak_timing_20ms` recounts original spike timestamps in 20-ms bins on the same trials, finds one post-cue peak per unit, and overlays CP/ACB densities. It applies no response-strength or significance filter; flat PSTHs have no peak. Outputs are in `results/experiments/active_function/region_peak_timing_dec10_20ms/`, separate from the original 50-ms results.

`run.py region_peak_timing --config region_peak_timing_width` filters broad responses: keep baseline-relative half-height peak widths ≤300 ms, using 20-ms PSTHs with Gaussian smoothing (sigma 20 ms). Peak time is unconstrained within the original 0–1 s search interval; widths are measured on both sides across the complete -2 to +3 s curve. Results in `region_peak_timing_dec10_20ms/short_peak_widths_300ms/` include per-unit widths, selection decisions, selected PSTHs, example curves, and percentages per peak-time bin. This does not measure the duration of lower-amplitude tails or validate response reliability.


`run.py region_peak_timing --config response_width_waveforms` compares those response widths with the source NWB spike-waveform metrics and peak-channel mean waveforms. It saves continuous-width correlations, broad/short response comparisons, waveform plots, and repeated held-out-unit prediction results under `region_peak_timing_dec10_20ms/width_waveform_association/`. Comparisons are repeated by region and for single units; waveform PCA and scaling use training units only. These are within-recording associations with the existing half-height response-width definition, not validation of total response duration or cell type.

`run.py cue_response_glm` fits descriptive go-cue response shapes for all 318 CP/ACB units in December 10, using 20-ms spike counts, a pre-cue baseline, and five overlapping temporal basis functions over 0–1 s. It validates on three contiguous chronological trial thirds, each held out in turn. `results/experiments/active_function/cue_response_glm_dec10/` stores full-data coefficients separately from fold coefficients, held-out prediction metrics, trial assignments, fitted curves, and a PCA view of normalized response shapes. It does not cluster units or replace the rich behavioral GLM cache.

`run.py timing_sorted_psth` reuses the population cache to show CP/ACB responses from 0–1 s in one heatmap ordered by peak time. Rows are scaled by their own largest absolute baseline change; purple/brown region and blue/orange/gray recorded cell-tag strips accompany the matrix. All units are retained, including flat units masked at the bottom. Settings are in `src/experiments/responses/configs/timing_sorted_psth.yaml`; figures, row identities, and arrays are saved under `results/experiments/active_function/timing_sorted_psth_dec10/`. Run inside an existing CPU allocation.

`run.py response_density` shows ACB and CP response distributions in separate panels with identical axes and a shared density color scale, using the original population PSTH's baseline change divided by each unit's mean firing. Both regions use equal unit weights and unit-integral distributions. Settings are in `src/experiments/responses/configs/response_density.yaml`; the focused and full-range figures, inclusion table, and density arrays are saved under `results/experiments/active_function/response_density_dec10/`. Earlier overlay figures remain available. Run inside an existing CPU allocation.

```bash
venv/bin/python run.py plot \
  embeddings="$ACTIVE_RUN/embeddings" \
  predictions=results/experiments/active_745502/celltypes/predictions.csv \
  color=p_ChAT
```

This computes a UMAP from one mean embedding per neuron, using available exported active windows. Add `features=/path/to/features.csv color=column_name` to inspect a GLM feature. The output includes a coordinate table for inexpensive redrawing.

The preserved active-model coordinates can be viewed immediately without loading spikes or a model:

```bash
venv/bin/python run.py plot \
  coordinates=results/nuclr/2026-09-15/155534_335131/nuclr_seed0/plots/cache/umap_session_mean.csv \
  color=label
```

The default plot cohort selects animal 745502. Use `cohort=all` for all recorded neurons in a saved table.

To produce the complete figure set from an embedding export in one pass:

```bash
venv/bin/python run.py plot suite=true cohort=all \
  embeddings=results/nuclr/2026-09-15/155534_335131/nuclr_seed0/embeddings \
  output=results/experiments/umap/active_2026-09-15
```

The suite fits one combined UMAP and colors it by cell type, animal, and session. It also fits a separate UMAP within each animal/session and colors available cell-type labels. Unlabeled units appear in gray. Session-specific layouts are independent; their coordinates cannot be compared directly. The suite retains all exported units, including multiunits, and saves coordinates, mean embeddings, provenance, and a ZIP of the PNG figures.

`venv/bin/python run.py plot --config plot_active_finetuned` applies this to animal 745502's three sessions using the final fine-tuned encoder. It requests `per_session_colorings=[cell_type,animal,session]`, producing three pooled PNGs and three colorings of each independent session fit (12 PNGs), plus an HTML gallery. Animal coloring is uniform for this one-animal cohort, and session coloring is uniform within each individual session. All colorings of a given fit reuse identical coordinates.

## Compare saved embeddings

`run.py glm_embedding_maps` creates side-by-side within-session UMAP/PCA views colored by individual full-recording GLM effects. The default December 10 configuration reuses its existing fine-tuned UMAP and fits PCA to L2-normalized embeddings without GLM supervision. Cue, common choice/outcome, right-minus-left choice, and reward-minus-omission maps share fixed coordinates; additional maps show pre-event, early, and late windows. Outlines distinguish supported parent groups with consistent fold signs, while all matched effects remain visible. Settings are in `src/experiments/responses/configs/glm_embedding_maps.yaml`; PNGs, coordinates, full kernels, PCA parameters, and an HTML report are saved under `results/experiments/active_function/glm_maps_dec10/`. Run inside an existing CPU allocation; no GLM or encoder is refitted.

`run.py active_feature_transfer` extends the individual-feature analysis to 12 GLM terms and four derived choice/outcome contrasts, testing December 10 → 18 and the reverse direction. Each full kernel gets its own two-axis model; scalar probability/history effects use one axis. Models use source-only scaling and five-fold source validation. Frozen transfer and original-embedding neighbor prediction are reported separately, with neuron-bootstrap intervals, SUA evaluation, and joint multiplicity correction across 108 full-feature and fixed-window target tests. Settings are in `src/experiments/transfer/configs/active_feature_transfer.yaml`; outputs are in `results/experiments/active_function/multifeature_dec10_dec18/`. Movement is marked unavailable for transfer because December 18 lacks it. Use an existing CPU allocation; this reuses saved GLMs and embeddings.

`run.py active_outcome_observed` checks the frozen other-session outcome predictions against observed spike counts in December 10 and 18. Rewarded and unrewarded trials are matched by choice side, both programmed probabilities, and nearby trial blocks. Outputs retain reward and omission traces, absolute and relative firing changes, single-unit evaluations, trial-block uncertainty, licking, and an explicitly exploratory common activation/suppression analysis. Settings are in `src/experiments/transfer/configs/active_outcome_observed.yaml`; the report and reusable per-neuron/per-trial data are in `results/experiments/active_function/outcome_observed_dec10_dec18/`. The same recordings supplied the embeddings, so this is observed-spike corroboration rather than independent-data replication. Run only within an existing CPU allocation.

`run.py active_cue_axes` examines one GLM feature: the full go-cue temporal kernel. It learns two linear PLS axes from December 10, checks held-out source neurons, and applies the frozen axes and kernel decoder to December 18. Existing clusters, recorded cell types, anatomy, physiology, and other GLM responses interpret the axes afterward. Source-to-target neighbor prediction is kept separate from within-target neighborhood coherence. Settings are in `src/experiments/transfer/configs/active_cue_axes.yaml`; the report, PNGs, neuron tables, full kernels, validation predictions, and serialized axes are in `results/experiments/active_function/cue_axes_dec10_to_dec18/`. Run only on an existing CPU allocation; GLMs and encoders are reused without refitting.

The new three-encoder comparison is configured by `src/experiments/transfer/configs/encoder_comparison.yaml`: `run.py encoder_comparison` matches original unit identities across historical active-pretrained, passive-pretrained, and fine-tuned exports; compares within-session geometry and label-free clusters; and runs diagnostic unit-held-out identity probes. It saves cluster assignments for downstream analyses. Historical noise-unit population context differs from the new exports, so only passive-pretrained versus fine-tuned isolates adaptation.

`run.py passive_cluster_enrichment` clusters passive recordings independently and tests ChAT versus labeled D1/D2 enrichment, preserving unknown labels. `run.py encoder_cluster_glm` uses the matched active clusters and frozen GLM cache for physiology-adjusted associations and independent cross-session matching. `run.py encoder_shared_prediction` evaluates train-only PCA/regularized CCA and held-out prediction of GLM summaries, with a configurable spline physiology sensitivity. All four workflows require an existing CPU allocation and have matching YAML configs alongside their analysis families under `src/experiments/`. Outputs are organized under `results/experiments/encoder_comparison/`, with full curves, memberships, tables, provenance, and validation records. These are exploratory analyses of encoder-trained recordings, not independent animal-level validation.

`run.py passive_transfer` matches the previously identified passive ChAT-enriched reference group across passive recordings, using source-only centroid/radius rules in each encoder's existing space. Target cell labels evaluate the correspondence and never choose candidates. The behavioral cohort is the intersection of pretrained and fine-tuned decisions; session centering and a firing-rate-only prototype are separate sensitivities. Source-animal exclusion and animal-block bootstrap summaries distinguish across-animal correspondence from within-animal reuse, although these animals were included in encoder pretraining.

Settings are in `src/experiments/transfer/configs/passive_transfer.yaml`; outputs are under `results/experiments/passive_transfer/reference_655572_20230515/`. `candidates.csv` retains all units and selection flags, `target_cluster_matches.csv` relates the matches to existing unsupervised clusters, and `unit_behavior.csv` stores per-unit running/whisking correlations, onset responses, and population coupling. Behavior uses canonical HDF5 signals on the source clock and the same eligible prestimulus intervals as the selected recording. `behavior_availability.csv` explicitly marks missing signals. Rate-matched controls share the recording and sorting category. Comparisons aggregate by animal, with single-unit and population-gap sensitivities; candidates remain provisional functional matches, not verified ChAT labels. `recording_quality.csv` flags internal population-wide spike gaps of at least ten seconds. This quality sensitivity was added after inspecting the first exploratory results; full-data results are retained. The workflow does not infer timing corrections or change existing embeddings.

`stage=match` only computes matching, `stage=behavior` reuses matching and computes behavior plus validation/reporting, `stage=audit` validates saved results and refreshes summaries, and `stage=plot` redraws audited outputs without rereading spikes. All stages run inside an existing CPU allocation. `index.html` and `figures_and_summary_tables.zip` provide the report and exportable summaries; the onset cache preserves full per-unit response curves.

`run.py active_choice_transfer` begins the active cluster–task direction with a frozen December 10 → December 18 readout in animal 745502. It retains full GLM right-minus-left contrast curves, including separate rewarded and unrewarded contrasts, and displays them by existing unsupervised cluster. Source-only nested unit validation selects a ridge penalty; target GLM features never choose transforms, penalties, or cluster matches. A source-cluster profile readout and predefined session-centering sensitivity accompany the primary fine-tuned/original-space readout. Recorded cell types and anatomy are retained for interpretation, not fitting. The feature is a conditional choice-associated response, not trial-choice decoding or reward prediction error. Settings are in `src/experiments/transfer/configs/active_choice_transfer.yaml`; `results/experiments/active_function/choice_dec10_to_dec18/` contains the report, per-neuron features and predictions, full observed/predicted curves, serialized readouts, and validation records. Run on an existing CPU allocation; it does not refit GLMs or encoders.

`venv/bin/python run.py joint_umap` uses `src/configs/joint_umap.yaml` to visualize the new fine-tuned encoder on passive and active exports together. It verifies matching encoder signatures, averages available windows per recorded unit, and fits one cosine UMAP shared by the animal- and session-colored PNGs. Active units use outlined diamonds; passive units use circles. Two independent passive-session maps are selected by ChAT-label count, preferring different animals. All exported single units and multiunits remain included. Results include reusable mean embeddings, coordinates, session counts, source provenance, an HTML gallery, and a PNG ZIP. Run on an existing CPU allocation; this does not train a model or infer cell types. Reusing the same output resumes cached means and combined coordinates only when configuration and export provenance match.

`venv/bin/python run.py cluster` uses the cached Sep 12 mean embeddings to cluster each recording independently on an existing CPU allocation. Settings are in `src/experiments/clustering/configs/cluster.yaml`. It builds cosine nearest-neighbor graphs in the original 48 dimensions and finds Louvain communities, excluding noise labels. Checks vary neighborhood size and random seed and repeat clustering with SUA only. The workflow compares waveform scalars and firing-rate/ISI summaries recomputed over the exported recording span, preserves missing features, and saves per-recording figures, unit assignments, feature effect sizes and exploratory corrected tests. Waveform associations are also checked after accounting for rate, sorting, depth and embedding availability. Saved UMAP coordinates are used only for display; cluster colors are recording-specific. Graph partitions and physiological differences do not establish cholinergic identity. Interrupted runs can resume cached feature extraction with identical settings; completed outputs are not overwritten.

To inspect labeled-neighbor agreement over time for December 10 using the September 12 export:

```bash
venv/bin/python run.py neighbors
```

Each labeled unit is a fixed heatmap row. At each 10-second window, the workflow finds its ten nearest other D1/D2-labeled units by cosine distance in the original 48D embeddings. Colors show the fraction sharing the query's class: dark red at zero, dark green at one. Missing queries or fewer than ten valid neighbors appear gray. All labeled sorting categories are included. The output retains exact neighbor identities and scores for inspection.

The neighbor-pair, pair-trace, task-association, pair-diagnostic, and task-neighbor plotting implementations remain under `src/experiments/neighbors/`. Their old session-specific presets referenced missing inputs and have been removed. To reuse these analyses, supply a complete configuration explicitly, for example `run.py neighbor_pairs --config /path/to/settings.yaml`. The task-neighbor plot is also available as `python -m src.experiments.neighbors.plots.task_neighbors --config /path/to/settings.yaml`.

`venv/bin/python run.py distance_task` screens direct cosine distances between all unique pairs of units present in >75% of the December 10 windows, including unlabeled units. `src/experiments/neighbors/configs/distance_task.yaml` configures the cohort and output. Selection uses training windows only; full one-minute blocks every four minutes are held out, with 30-second guards. Models control slow time trends, nonlinear terms of both firing rates, movement, availability and mean population distance excluding the pair. Candidates are evaluated by held-out error reduction for each task group, with predefined population-control and spike-pattern sensitivities. Window-level ISI/Fano features require at least ten spikes. The existing encoder was pretrained on this session: validation concerns within-session task associations, not encoder generalization. This CPU workflow uses existing exports and does not train or infer a new model. Stages `discover` and `validate` reuse the prepared output when explicitly requested.

For a basic linear comparison of session and animal identity in the two saved embedding sets:

```bash
venv/bin/python run.py probe
```

This uses the mean embeddings cached by the UMAP suites, keeping the original 48 dimensions. It matches the same units across exports and uses identical neuron splits, training-only standardization, and a fixed regularized logistic readout. It also tests animal decoding with entire sessions held out from readout fitting. These are readout evaluations on cohorts already used for encoder pretraining. Outputs are saved under `results/experiments/identity_probe/sep12_vs_sep15`.

## Preserved results and removed caches

Historical `results/nuclr/` contents are preserved as recorded. New recording-based work uses HDF5 files. PSTH and tuning workflows read trials directly through `src/data/task.py`; running a GLM first is unnecessary. Analyses of fitted GLM properties still require their corresponding model results.

Historical configs still describe their original locations. For a new export from a preserved active checkpoint, use `--config export_active` and select the desired HDF5 cohort explicitly. Old model weights can initialize new runs when architecture and sampling match; exact resumption of legacy cache-based runs is not supported. New checkpoints resume against their saved HDF5 selection fingerprint; `data_root=/new/location` changes the storage location without changing selection semantics. Existing active HDF5 exports from older schemas must be regenerated.

New embedding manifests retain the complete window schedule, including silent windows and gaps between eligible intervals. Analyses that align embeddings with recording time require these new exports. Historical embeddings remain usable for analyses that need only the saved vectors and metadata.

The earlier schema 2.1.0 preprocessing run covered 48 recordings across 23 sessions and four animals. Its raw data and processed files are now preserved under `/home/jposchl/data/archive/allen_striatum_2026-11-06/`. The current raw delivery at `/home/jposchl/data/raw/dynamic_foraging_raw/` contains 11 annotated recordings across four animals. The interval audit is in `results/data_audit/2026-11-06/`. Historical results refer to the earlier exports and annotations; replacing an active file does not update those results.

## Pooled static neuron and trial reconstruction

```bash
venv/bin/python scripts/train_pooled_trial_reconstruction.py
```

The preset in `src/configs/pooled_trial_reconstruction.yaml` fits December 10, December 18, March 31, April 2, and April 9 for ten epochs. It selects CP/ACB SUA and MUA units, retaining December 18's missing-anatomy units. Initialization uses the existing bout-conditioned NuCLR checkpoint, whose earlier pretraining included six recordings; this reconstruction run uses only the five listed recordings.

One shared encoder supplies pooled static neuron features and temporally ordered population features for the trial latent. There are no neuron lookup parameters or neuron-specific trial codes. Pooled features are refreshed once per epoch under that epoch's masks; the shared static readout receives reconstruction and neuron-geometry gradients, while the backbone receives reconstruction, trial-geometry, and NuCLR gradients. Evaluation refreshes pooling with current weights and fixed diagnostic masks, using the same static code across every trial of a neuron.

Targets are unsmoothed 100-ms firing changes from a −2 to −0.5 s baseline, in a −0.5 to +3 s bout-onset window, divided by a fixed neuron scale. Both geometry losses rank detached masked-reconstruction substitution costs. Every eligible trial is used each epoch; diagnostics concern familiar trials, not held-out-trial generalization. The saved configuration records normalization, baseline regularization, masking, selection, and sampling details.

Outputs under `results/experiments/trial_reconstruction/pooled_static_five_sessions_10epochs/` include the final model and optimizer checkpoint, `training_history.csv`, `loss_curves.png`, per-epoch neuron/trial embeddings and metrics, and reconstruction PNGs for every recording and epoch. Open `index.html` to compare the figures. For another run, supply a new `output=...` path; the runner refuses to overwrite an existing run.

To continue this run to 30 total epochs, use `venv/bin/python scripts/train_pooled_trial_reconstruction.py --resume --config results/experiments/trial_reconstruction/pooled_static_five_sessions_10epochs/config.yaml epochs=30`. Resume restores model and optimizer state, reuses the prepared trial data and fixed diagnostic masks, preserves the starting checkpoint, and appends epochs in the same output folder. Only the total epoch target may change. New checkpoints also save PyTorch RNG state; older checkpoints resume with fresh dropout randomness.

### December 10 with learned neuron identities

`venv/bin/python scripts/train_learned_neuron_trials.py` uses `src/configs/learned_neuron_dec10.yaml` to train a fresh encoder and one learned static 128D embedding per December 10 neuron for 30 epochs. It reuses only that recording's prepared spike windows and normalization, without loading pretrained model weights. The identity contrastive objective and pooled static features are removed; masked reconstruction and both neuron/trial substitution-geometry objectives remain. New neurons require fitting embeddings.

Results are written to `results/experiments/trial_reconstruction/dec10_learned_static_fresh_30epochs/`, including every-epoch reconstruction figures, embeddings, loss history, latest and best-diagnostic checkpoints, and `index.html`. Diagnostics use the original fixed masks and all eligible trials. The infrequent-response group contains the top quartile of neurons by the fraction of spikes concentrated in their most active 10% of trials. `--smoke output=/tmp/dec10_smoke` runs one small real-data step; `--resume --config <run>/config.yaml epochs=<total>` continues a completed nonsmoke checkpoint, preserving neuron identity order and optimizer state.

For a fresh run with distributed held-out trials, use `venv/bin/python scripts/train_learned_neuron_trials.py --config src/configs/learned_neuron_dec10_validation.yaml`. This preset runs 100 epochs and holds out approximately 15% of eligible trials in one short contiguous block per equal-duration recording segment (ten segments). Candidate splits are balanced by choice/outcome counts without using neural responses. Any training baseline/response window overlapping a held-out window is purged.

Baseline priors are recomputed from raw training baseline counts; neuron scales, reference mean responses, condition weights, and infrequent-response membership also use training trials only. Held-out trials supply their observed baseline, visible response bins, population activity, and bout events at inference. They never enter optimizer updates. The latest checkpoint and the checkpoint with the lowest validation MSE are saved separately. This tests reconstruction on new trials from known neurons within the same recording; validation also selects the checkpoint and is not an untouched test set.

Results under `results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs/` include a split timeline/CSV, training-versus-validation loss curves, and held-out reconstruction figures every epoch. Display averaging stays within each held-out time block; numerical metrics use unsmoothed bins. The same runner supports resuming this run from its saved config while preserving the split and training-derived normalization.

`venv/bin/python scripts/plot_reconstruction_latent_maps.py` maps the best validation checkpoint's static neuron codes, trial codes, combined decoder hidden representations, and decoded response curves. It reuses saved fixed-mask trial embeddings without retraining. PCA and UMAP fit training-trial points only; large pair maps fit UMAP on a seeded sample of 100 training trials per neuron and transform the remaining points. Static maps show neuron metadata and training-derived task rate contrasts; trial and pair maps show choice, outcome, time, and split membership. PNGs, coordinate CSVs, projection variance, and a gallery are saved to the run's `latent_maps/` directory. Configuration is in `src/configs/reconstruction_latent_maps.yaml`.

### Reconstruction with frozen session-averaged NuCLR identities

`venv/bin/python scripts/train_frozen_nuclr_reconstruction.py` uses
`src/configs/frozen_nuclr_reconstruction.yaml` for 50 epochs across the 11 current
recordings. It retains CP/ACB SUA/MUA units with non-missing `drift_ptp`, without
`default_qc`. The fixed 20-second CP/ACB NuCLR checkpoint supplies one identity
per neuron: the arithmetic mean of every complete, non-overlapping eligible
behavior window, including silent windows. These features are exported once,
layer-normalized without learned parameters, and never updated during training.

One freshly initialized, bout-aware trial encoder and one decoder are shared
across recordings. The response target and masking follow the older reconstruction
experiment: baseline-relative 100-ms rates from −0.5 to +3 s around bout onset,
with 35% masking in 200-ms blocks. Every eligible trial appears once per epoch.
Each optimizer step combines at least two sessions, and trial substitution costs
compare donors across those sessions while preserving each recipient's neuron
features and targets. The shared trial-ranking objective has weight 0.1 after
one warmup epoch. There is no trainable neuron lookup, session-specific network,
or neuron-geometry objective on the frozen codes.

The run writes checkpoints, fixed-mask reconstruction figures, and a local
`index.html` gallery under
`results/experiments/trial_reconstruction/frozen_nuclr_cp_acb_shared_50epochs/`.
These are familiar-trial diagnostics with full-session identity context, not
held-out generalization. Shared training does not guarantee session invariance.
After training, run
`venv/bin/python scripts/analyze_frozen_nuclr_reconstruction.py <run-directory>`
to inspect trial latents by session/animal/task and cross-session substitution
geometry. `--smoke output=/tmp/<new-directory>` performs two real-data mixed
steps; `--resume --config <run-directory>/config.yaml epochs=<total>` restores
the optimizer and random states and continues to the requested total epochs.
The resume command also permits `evaluation_every=5` to change diagnostic frequency
without changing the training objective. Each diagnostic epoch saves cosine
15-neighbor agreement for session, animal, outcome, and choice, with self-neighbors
excluded and random-label expectations. `neighbor_agreement_over_epochs.png`
and `neighbor_label_agreement.csv` track the same fixed-mask trials across epochs;
`session_neighbor_agreement.csv` reports the individual sessions. Final UMAP
analyses are saved in epoch-specific subdirectories to preserve earlier views.

### Fine-tuning session-averaged NuCLR for reconstruction

`venv/bin/python scripts/train_finetuned_nuclr_reconstruction.py` uses
`src/configs/finetuned_nuclr_reconstruction.yaml` to train a fresh reconstruction
model for 50 epochs. The shared trial encoder and decoder are randomly initialized
with seed 17, and both AdamW optimizers start empty. No reconstruction checkpoint
is loaded. Only the neuron encoder starts pretrained, from the original 10-epoch
CP/ACB NuCLR checkpoint. Its learning rate is 1e-5, versus 1e-4 for reconstruction.
Both trial- and neuron-substitution geometry have weight 0.1 and use cross-session
donors from the first epoch. Neuron swaps retain each recipient's trial state and
response normalization. Results are saved under
`results/experiments/trial_reconstruction/fresh_reconstruction_finetuned_nuclr_cp_acb_50epochs/`.
The epoch-zero checkpoint records the random weights and empty optimizer states.

All 2,249 complete 20-second windows contribute to session means, including silent
windows. NuCLR stays fixed while reconstruction trains through an epoch; gradients
to its raw session means accumulate. Replaying all context windows applies those
gradients to nuCLR via the chain rule, then one nuCLR optimizer step updates the
encoder. This is alternating optimization, with 297 reconstruction updates and one
nuCLR update per epoch. The encoder uses evaluation mode in both identity passes
so dropout does not change the quantity being differentiated; it remains trainable.
The trial encoder keeps 25% dropout. The contrastive projector is unused and frozen.
No neuron lookup parameters are introduced.

Diagnostics recompute identities after each nuCLR update and report fixed-mask
reconstruction and cosine 15-neighbor label agreement at epoch 0, epoch 1, and every
five epochs. The same analysis runner above supports the fine-tuned run. Combined
checkpoints include both models and optimizers; `nuclr_finetuned.pt` exports the
final neuron encoder for the normal nuCLR loader. Results remain familiar-trial
measurements using full-session context, and shared geometry does not impose
session invariance. `--smoke output=/tmp/<new-directory>` checks two mixed batches
and an actual full-window nuCLR gradient update.
