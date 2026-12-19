# Official M/S-OWODB workflow

See [the active author protocol](../../docs/owod-benchmarks.md).

1. `manage_data.py plan/check/prepare/verify`: own experiment data preparation and verification.
2. `prepare_benchmarks.py`: internal serializer for released ImageSets and original annotations.
3. `prepare_protocol.py`: register already-serialized author annotations with an image root.
4. `run_benchmark.py`: preflight and run four tasks with separate balanced finetuning.

The released lists and their pinned hashes are embedded in
`data/owod/{m-owodb,s-owodb}/split_manifest.json`.
Custom/pilot manifests and unverified overrides are rejected.
Read-only historical reporting lives in `tools/analysis/` and model components
remain in `models/`.

See [the data guide](../../docs/data-preparation.md) for raw sources and commands.

`download_data.py --benchmark both` resumes official COCO/ORE sources and DINO
backbone weights. It records sources/hashes and safely extracts ZIPs; ORE Drive
access requires gdown. An empty/unavailable author folder is a failure, not permission
to reconstruct the M annotations heuristically.

`prepare_voc.py --downloads <directory>` safely extracts the three original VOC
TAR releases into `data/raw/voc/`, verifies their original lists against pinned M
lists, and publishes the required 21,503 VOC image/XML pairs in `data/raw/ore/`.
Archive/member hashes and image/XML checks are recorded. This prepares the VOC
component only; it does not fabricate COCO XML or register an incomplete M benchmark.

### Diagnostics and historical experiments

[diagnostics/](diagnostics/) contains offline probes, replays, audits, traces
and task-specific launchers. Run Python modules from the repository root in
the `tree-detr` environment, for example
`python -m tools.owod.diagnostics.probe_discovery_checkpoint --help`.
The shared `run_instance_pilot.sh` entry point remains in `tools/owod/`.
See the [experiment notes](../../docs/notes/README.md) for individual studies.
For a run pinned to a commit or source digest, use its original checkout and
plan when resuming. The directory move changes the source digest.

`diagnostics/run_mowodb_background_pair.sh` runs a fresh paired full-data Task 1 diagnostic
on physical RTX 3090 GPUs 0/1: focal v8 reference, then v9 trusted-background
novelty negatives, eight epochs each. It binds initialization/source/plan,
rejects occupied GPUs, resumes unchanged runs and writes `comparison.json`.
See [settings, launch and evidence limits](../../docs/notes/mowodb-background-experiment.md).

`diagnostics/run_discovery_study.py` owns download → exact split preparation and image validation
→ discovery / discovery-no-message / discovery-scratch chains → paired final-epoch AP50.
Progress, subprocess logs and reports are stored under its output directory. Re-run
the same command to resume; no completed chain means no AP improvement conclusion.
Its single-GPU batch setting is recorded separately from the author data protocol.

`validate_discovery.py --output output/discovery/mechanisms.json mechanisms --device cuda`
checks controlled learning/state mechanics, not real-image AP. The `compare` subcommand
requires all seven completed training phases and actual saved training settings.
See [implementation, evidence and limitations](../../docs/notes/owod-discovery-transition-design.md).

`local_transition_check.py` is the explicitly authorized local diagnostic: identical-capacity
graph/self-loop Task 1 comparison, followed by Task 2 transfer/scratch and separate author
balanced finetuning. Uses verified manifest hashes, official image identities/transforms and
the full test set. Short update budgets and disabled Task 2 risk suppression are recorded;
these are not official training schedules. Diagnostic states cannot initialize formal runs.
`--study optimization --steps 900 --task2-steps 300 --finetune-steps 120` evaluates
hierarchical versus focal-consistent independent scoring on identical weights, then
hard versus soft routing from the same fresh Task 1 parent with inheritance disabled.
Each evaluation forward produces both scorers plus a known-only diagnostic; the latter
is never presented as an OWOD result. Full author test coverage is required for every
reported comparison. Specify a fresh `--output` directory.
`local_discovery_check.py` records the earlier capacity-confounded Task 1 check; use the new
paired diagnostic for the current idea. Both preserve previous outputs.

`run_benchmark.py --method graph-adapter` runs persistent class adapters with
GNN risk gates, including calibration on completed tasks. See
[method configuration and limits](../../docs/notes/graph-routed-adaptation.md).

### G1-4c Task 2 known-rank ablation

`diagnostics/run_m_task2_g1_4c_rank_ablation.py` reuses the completed same-parent Task 2
increment and the archived four-epoch balanced-finetune command. The new input
plan pins the same-parent `input-plan.json` and `comparison.json` as
`same_parent_plan` and `same_parent_comparison`. `candidate_increment` supplies
the checkpoint and its completion marker. Each record contains a path and its
SHA-256. Use `known_rank_coef` of `0.25` or `0.0`, with a separate output
directory per value. The archived candidate at `1.0` and `frozen` supply the
references. The report includes both scoring views, changes in metrics and slot
counts versus `1.0`, and the original G1-4c checks versus `frozen`.

From the Linux repository root in the `tree-detr` environment, use the pinned
diagnostic Git checkout and its matching `refs/owod/diagnostics/<run-id>`.
Supply the input plan in the run directory on the server and use the verified
shared CUDA extension. Use these commands for the `0.25` arm.

```bash
run=m-task2-g1-4c-rank-025-20261209
out="$PWD/output/dual-protocol-reactivation-20261201/$run"
scripts="$out/source/tools/owod"
if [[ -d "$scripts/diagnostics" ]]; then scripts="$scripts/diagnostics"; fi
sha=$(sha256sum "$out/input-plan.json" | cut -d ' ' -f1)
PYTHONPATH="$out/source:$PWD" CUDA_VISIBLE_DEVICES='' python -B \
  "$scripts/run_m_task2_g1_4c_rank_ablation.py" \
  --plan "$out/input-plan.json" --plan-sha256 "$sha" --output "$out" --preflight \
  >"$out/preflight.log" 2>&1
printf '%s\n' "$?" >"$out/preflight-exit-code"
bash "$scripts/run_g1_task1_pair.sh" G1-4c-rank "$GPU_UUID" rank-025
tail -F "$out/console.log"
```

Set `GPU_UUID` to the verified idle RTX 3090 UUID before launch. For the `0.0`
arm, use `rank-0` in the run name and launcher argument. The result is written
to `comparison.json` in the corresponding run directory.

### Four-task training-source panels

The panel experiments use `formal=false`, `paper_comparable=false` and
`author_test_evaluations=0`. Never use their weights to initialize an author
benchmark. The original manifests, author memory lists and archived parent
remain read-only. Use `python -m tools.owod.training_panels --help` to inspect
the sealing arguments. Prepare a SHA-256 map from training images only for
each protocol, keyed by the released source ID. Use both maps, the pinned
10r training and known split, and the two original 10v unknown panels to seal
M and S together. A missing image hash or changed seal is fatal.

At each stage add up to 1,655 held-out images covering current classes and
carry forward earlier known images. Reserve 1,024 future-only images at each
of Tasks 1–3. Keep the original M Task 1 panels. New panels exclude all author
memory images and all images seen by the reused detector. Exclude the global
union of panel identities and byte aliases from each derived training set,
including balanced finetuning and GNN calibration. Remove existing conflicts
without substitutions. Record all removals in the seal.

Pass `--training-panels SEAL_PATH SHA256` with `--full-10plus3`. Report
training-source panels separately from L3 full-data runs. M discovery
also requires `--panel-parent CHECKPOINT` for the pinned G1-6-11 epoch 10 model.
This starts with calibration of stage 0 and trains six phases totaling 39
epochs. The archived Task 1 measurements are reused. S discovery and both
controls start independently at Task 1 from DINO and train 49 epochs each.
For panel training choose `--nproc-per-node 1 --batch-size 2` or
`--nproc-per-node 2 --batch-size 1`. Keep the layout fixed from the first
training step through the final endpoint. A single rank drops an unmatched
last image in an odd-length training set. DDP uses a padded sampler and
distributed gradient reduction, so the optimization trajectories can differ.

`--prepare-panel-gnn` runs only the single-device M stage 0 calibration.
For unchanged settings replace this flag with `--resume` to start training.
To use a completed calibration from a two-rank plan before any training,
replace the flag with `--prepared-panel-plan-sha256 SHA256` and select
the single-rank layout. Use the SHA-256 of the original `benchmark_plan.json`.
The runner verifies that plan, parent, seal, filtered annotations, GNN and
receipt, preserves the original plan, and writes `benchmark_plan_1x2.json`.
Subsequent restarts use the same arguments plus `--resume`.
Use `--dry-run` to inspect the planned commands before any GPU launch.
Known AP50 and proxy recall use separate image sets. Interpret WI using the
recorded prefix and achieved recall. Task 4 has no unknown evaluation.

### Four-task training schedules

Each protocol starts independently. Task 1 has one increment. Tasks 2–4
each have an increment followed by balanced finetuning on the released lists.
The totals below count detector training epochs across seven phases.

| Purpose | Options for `run_benchmark.py` | Increment | Finetune | Total per protocol |
| --- | --- | ---: | ---: | ---: |
| G1-6-11 development, all four tasks | `--g1-6-11 --compressed-10plus3` | 10 | 3 | 49 |
| Matched Deformable DETR control, all four tasks | `--full-10plus3 --method control` | 10 | 3 | 49 |
| G1-6-11 paper schedule with gates | `--g1-6-11` | 50 | 20 | 260 |
| Formal G1-5 | `--g1-5` | 50 | 20 | 260 |
| Compressed G1-5 with milestone gates | `--g1-5 --compressed-10plus3` | 10 | 3 | 49 |
| Legacy G1-6-11 without score stops | `--full-10plus3 --method discovery` | 10 | 3 | 49 |
| G1-5 finetuning ablation | `--g1-5 --ablation-50plus3` | 50 | 3 | 209 |

Keep the original checkout, plan, output directory and checkpoints for
existing jobs. In particular, the December 10 G1-5 plan used 50+3. Its
checkpoints predate the schedule tag. Resume it only with its original code.
New runs require separate directories and their own checkpoint chains.
Only the completed 50+20 chain qualifies for formal reporting.

### G1-6-11 development and paper schedules

Use `--g1-6-11 --method discovery --instance-mode matched --discovery-scoring focal`
with `--recipe ow-detr-paper`, the author manifest, DINO R50, seed 42, two
ranks of batch 1 and activation checkpointing. Add `--compressed-10plus3`
for development. Both schedules derive proposal size weights from released
Task 1 boxes and retain level alignment and within-class ranking. Subsequent
tasks inherit the detector and use the G1-5 calibration, adapters and
distillation settings. Start the paper run independently from DINO.

On 10+3 the launcher records each phase in `endpoint.json` and continues
through Task 4 regardless of scores. Missing checkpoints, incomplete
phases or invalid metrics still block progress. Compare with
`--full-10plus3 --method control` on the same protocol, data, seed,
optimizer schedule and batch layout. Omit `--training-panels` for both.
Use cumulative epochs 10, 23, 36 and 49 for task comparisons. Keep the
other three increment endpoints for diagnosing finetuning effects.

On 50+20 the Task 1 increment and Task 2 finetune endpoints must strictly
exceed the original protocol-specific thresholds at epochs 50 and 120.
A failed gate writes `g1_6_11_stopped.json` and terminates the chain.
Only a complete 50+20 chain can supply paper results.

For the server wrapper, use a clean checkout pinned at
`refs/owod/formal/g1-6-11-50plus20` for both budgets. Run from the Linux
repository root in the `tree-detr` environment, with the existing `zhy`
session and two verified idle RTX 3090 UUIDs in `GPU_A` and `GPU_B`.
After launch authorization the M development command and log path are

```bash
commit=$(git rev-parse --verify 'refs/owod/formal/g1-6-11-50plus20^{commit}')
bash tools/owod/run_g1_5_formal.sh m-owodb "$GPU_A" "$GPU_B" --g1-6-11 --compressed-10plus3
out="output/dual-protocol-reactivation-20261201/g1-6-11-m-10plus3-${commit:0:12}"
tail -f "$out/console.log"
```

For the paper schedule, omit `--compressed-10plus3` and use `50plus20` in
the output path. S requires M completion at the same commit and schedule.
Switch to `s-owodb` and `g1-6-11-s-` for S. Keep the recipe and schedule
unchanged on resume.

### Matching control and legacy discovery entry point

Use `run_benchmark.py --full-10plus3` with the author manifest, DINO R50,
`--recipe ow-detr-paper --seed 42 --nproc-per-node 2 --batch-size 1
--activation-checkpointing` and a new output root for each chain. The recipe
selects the detector and evaluation settings. The training budget is reduced
to 10 increment epochs per task and three balanced epochs for Tasks 2–4.

For the main method add `--method discovery --instance-mode matched
--discovery-scoring focal`. Task 1 uses G1-6-11 with size weights computed on
released Task 1 training boxes. Task 2 inherits the trained detector. The
remaining phases use the G1-5 adapter, calibration and distillation settings.
Use `--method control` for plain Deformable DETR on the same schedule.
Start each protocol independently. Never initialize from a screening run.

Each phase writes `endpoint.json`. Report Task 1 after increment and Tasks
2–4 after balanced finetuning. Paper scores are recorded for comparison and
do not stop the chain. Use `--resume` only with the original plan and valid
checkpoints. The root `benchmark_complete.json` records the plan digest.

### G1-5 formal chain and finetuning ablation

`run_benchmark.py --g1-5` uses the selected G1-4c weaker-distillation arm.
Task 1 uses matched instance transfer and a 0.5 duplicate-novelty IoU. Tasks
2–4 open the decoder and box head, distill Previous classes during increment
and Current classes from the increment checkpoint during balanced finetuning.
Evaluation uses native representative refill through Task 3. Task 4 has all
80 classes and evaluates the known outputs.

All G1-5 schedules use an increment learning rate of `5e-5` (backbone `5e-6`),
finetuning at `1.5e-5` (backbone `5e-7`), zero known-rank loss, seed 42
and two ranks with batch 1. The formal schedule uses 50 increment epochs
and 20 balanced finetuning epochs. Add `--compressed-10plus3` to shorten
these phases to 10 and 3 epochs with the same G1-5 Task 1 settings.
Both schedules place the learning rate step and evaluation at the phase
end. Both require every applicable metric to exceed its floor at Task 1
increment and Task 2 finetune. The compressed run can therefore stop
after 10 or 23 detector epochs, with `g1_5_stopped.json` recording the stop.

The 50+3 ablation records each phase in `endpoint.json` without a
score-based stop. Use only one G1-5 schedule modifier per run.
`benchmark_plan.json` and the final `benchmark_complete.json` identify
the schedule. Only 50+20 sets `paper_schedule=true`.

For the server wrapper, pin the verified candidate commit containing these
schedules at `refs/owod/formal/g1-5-50plus20` in the shared repository.
Use a clean source checkout at that commit. From the Linux repository root
in the `tree-detr` environment, with the existing `zhy` session and two
verified idle RTX 3090 UUIDs in `GPU_A` and `GPU_B`, the formal M command is

```bash
commit=$(git rev-parse --verify 'refs/owod/formal/g1-5-50plus20^{commit}')
bash tools/owod/run_g1_5_formal.sh m-owodb "$GPU_A" "$GPU_B"
out="output/dual-protocol-reactivation-20261201/g1-5-m-50plus20-${commit:0:12}"
tail -f "$out/console.log"
```

For the compressed G1-5 run, use the same pinned checkout with the new
schedule option and a separate output directory.

```bash
commit=$(git rev-parse --verify 'refs/owod/formal/g1-5-50plus20^{commit}')
bash tools/owod/run_g1_5_formal.sh m-owodb "$GPU_A" "$GPU_B" --compressed-10plus3
out="output/dual-protocol-reactivation-20261201/g1-5-m-10plus3-${commit:0:12}"
tail -f "$out/console.log"
```

For the ablation, append `--ablation-50plus3` to the wrapper command and use
`50plus3-ablation` in the directory name. For S, use `s-owodb` and `g1-5-s-`
after M completes at the same commit and schedule. Append `--resume` only
to the original command. The historical ref and output directories stay separate.
