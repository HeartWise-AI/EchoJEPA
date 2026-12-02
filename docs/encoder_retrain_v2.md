# Encoder retrain v2: from the archive manifest to the first arm

The ordered steps that build the v2 pretraining manifests and run the first V-JEPA 2.1 ViT-B arm and its control
arm. Every command is run by hand. All outputs hold patient identifiers or paths, so they go under a private
folder (`$R` below), never inside the repository. The paths below are placeholders.

The builders are tested on synthetic data (`tests/data/test_retrain_manifests.py`, `test_retrain_stills.py`,
`test_build_pretrain_monitor.py`, `test_build_pretrain_exclusion.py`). The flags come from each script's argparse
definitions. The stills arm was run with the 2-GPU configs of step 8. Runtimes marked *not measured* are estimates
and should be replaced by the first measured value.

```bash
PY=<python of the training environment>
REPO=<this repository>
R=<private retrain folder>
ARCHIVE=<private archive folder>
BASE=$ARCHIVE/manifests/videos.parquet
VIEWS=<view classifier s5 predictions>.parquet
PROD=$ARCHIVE/production
DEID=<de-identification lists folder>
# Stills arm only (step 4b): the RADAR still table v1.1 (`stills.csv`, the population of the OCR PHI samples) as
# $STILLS, and the two OCR PHI check folders whose flagged stills are removed.
OCR_FRESH=<OCR PHI check folder 1>
OCR_RECHECK=<OCR PHI check folder 2>
cd $REPO
```

Leave `ECHOJEPA_LEGACY_YBR_FIX` unset. When it is unset, the load-time colour fix is on. Each run records this
setting in `run_record.jsonl` (`colour_fix`), together with the checksum of the exception list.

## Inputs

| Input | Path | Notes |
|---|---|---|
| Base manifest | `$BASE` | The archive per-video table. Its `in_inclusive` clips of the train split are the input. |
| Exclusion | `$R/exclusion/v1/exclusion_patients.csv` | Frozen. `build` checks its sha256 against the `MANIFEST.json` next to it and also uses `study_patient_map.csv` from the same folder. |
| Monitor | `$R/monitor/v1/{monitor_clips.csv,monitor_labels.csv,monitor_patients.csv}` | `monitor_patients.csv` is removed from training with `--drop-patients`. |
| View labels | `$VIEWS` (s5, 27 classes, `view` column) | One row per base clip, except a few that have no label: clips s5 could not read (most of them deleted by de-identification) and black clips left out of the s5 run. Count those that are `in_inclusive` train clips before step 4 (`--drop-missing-views`). |
| View families | `configs/data/pretrain_view_families_v2.yaml` (`families_v2_s5`) | v1 (`families_v1_20view`) is kept unchanged for the older labels. |
| De-identification: black clips | `$DEID/<black clips list>.csv` | One row per black clip (`avi_path`). It can be passed as is. |
| De-identification: deleted clips | rows with `status == deleted` in the de-identification change lists in `$DEID` | Do not pass these files whole: they also list re-masked clips that must be kept. Step 3 writes the deleted rows to a separate file. |

**OTHER cap.** `--other-cap-share 0.25` caps OTHER at a quarter of the whole manifest. Under the s5 labels OTHER
is below that share, so the cap does not bind; under the old 20-view labels it would have bound.

## 1-2. Header and frame-hash passes (can run in parallel)

```bash
mkdir -p $R
$PY data/retrain_manifests.py headers    --base $BASE --out $R/headers.parquet      --workers 32
$PY data/retrain_manifests.py frame-hash --base $BASE --out $R/frame_hashes.parquet --workers 32
```

- **Input:** the unique `dicom_path` and `video_path` values of the `in_inclusive` train rows (defaults
  `--splits train --valid-column in_inclusive`).
- **Output:** `$R/headers.parquet` and `$R/frame_hashes.parquet`, each with a `.info.json` that holds the status
  counts and sha256, plus a `.parts/` folder.
- **Resuming:** a rerun skips the parts that are already written (one part per 20,000 paths).
- **Runtime:** *not measured.* Time the first parts printed by `[headers] part i/N` and extrapolate. Both passes
  read the video store, so running them together may slow each one down.

## 3. Deleted-clip drop list

```bash
mkdir -p $R/drop_lists
$PY - <<'EOF'
import pandas as pd
d = "<de-identification lists folder>/"
rows = [pd.read_csv(d + f, usecols=["avi_path", "status"], dtype=str)
        for f in ("<change list 1>.csv", "<change list 2>.csv")]
deleted = pd.concat(rows).query("status == 'deleted'")[["avi_path"]].drop_duplicates()
print(len(deleted), "deleted clips")  # compare with the de-identification record
deleted.to_csv("<private retrain folder>/drop_lists/deid_deleted.csv", index=False)
EOF
```

This takes seconds. `build` records the sha256 of the file.

## 4. Build

```bash
$PY data/retrain_manifests.py build --base $BASE \
    --exclusion $R/exclusion/v1/exclusion_patients.csv \
    --headers $R/headers.parquet --frame-hashes $R/frame_hashes.parquet \
    --drop-patients monitor=$R/monitor/v1/monitor_patients.csv \
    --drop-list deid_deleted=$R/drop_lists/deid_deleted.csv \
    --drop-list deid_black=$DEID/<black clips list>.csv \
    --views $VIEWS --drop-missing-views $N_MISSING_VIEWS \
    --families configs/data/pretrain_view_families_v2.yaml --frames-per-clip 16 32 \
    --other-cap-share 0.25 --out $R/manifests_v1
```

- **Outputs in `$R/manifests_v1/`:**
  - `train.csv`: every kept clip.
  - `train_<family>.csv`: one file per family.
  - `datasets_snippet_16f.yaml` and `datasets_snippet_32f.yaml`: `datasets`, sqrt-n `datasets_weights`, and
    `dataset_fpcs` with one entry per family.
  - `clips.parquet`: every input clip with its decision and reasons.
  - `provenance.json`: input sha256 values, a waterfall of clips removed per rule, `view_labels`, `other_cap` and
    `families`.
- **`--drop-missing-views $N_MISSING_VIEWS`:** the number of unlabelled `in_inclusive` train clips counted under
  Inputs. With both drop lists, no kept clip should be missing a view label; without them, those clips would be
  dropped. If more are missing, the build stops, so a `--views` file that labels another table cannot empty the
  manifest without anyone noticing.
- **Checks:** the build refuses to run when a view has no family. It runs the trainer's overlap check on the files
  it has written. It never overwrites `--out`.
- **Runtime:** "minutes" according to the module docstring. *Not measured* on the full table.

## 4b. Stills manifest (the arm with stills)

The arm `pretrain-v2-scratch-od4-16f-8fps-lr2e-4-stills10.yaml` adds de-identified Doppler/measurement stills to
the video clips. `data/retrain_stills.py build` reads the RADAR still table (`$STILLS`, one row per still PNG) and
keeps a still only when:

- its manufacturer is on the allow-list. The default list is the vendors that passed the per-vendor stills PHI OCR
  check. Those results are private: they are kept in a JSON file outside the repository
  (`{"passed": [...], "small_sample": [...], "failed": [...]}`), named by `ECHOJEPA_STILLS_VENDOR_POLICY`, which
  the builder and the trainer both need. Vendors with no flag but too few sampled stills are excluded unless
  `--include-small-sample-vendors` is given. A failed vendor, an empty manufacturer or any other name is never
  allowed. The stills configs hold a placeholder (`your_passed_vendors`) in place of the names;
- no OCR PHI sample (`--flagged`, repeat per check folder) flagged it;
- its patient is in the train split of the archive patient split, and is neither on the exclusion list nor among
  the monitor patients;
- its year is 2024 or earlier;
- its study has a clip in the built video manifest (`--video-manifest`), so the stills come from the same studies
  as the clips.

```bash
export ECHOJEPA_STILLS_VENDOR_POLICY=/your_private/stills_vendor_policy.json  # also set when training the stills arm
$PY data/retrain_stills.py build --stills $STILLS \
    --patient-splits $ARCHIVE/splits/patient_splits.csv \
    --exclusion $R/exclusion/v1/exclusion_patients.csv \
    --drop-patients monitor=$R/monitor/v1/monitor_patients.csv \
    --video-manifest $R/manifests_v1/train.csv \
    --flagged $OCR_FRESH --flagged $OCR_RECHECK --out $R/stills_v1
$PY data/retrain_stills.py snippet --stills-manifest $R/stills_v1/stills.csv --share 0.1 \
    --video-manifest $R/manifests_v1/train.csv --frames 16 --out $R/stills_v1/snippet_16f.yaml
```

- **Outputs (private folder):** `stills.csv` (the manifest), `stills_kept.parquet`, `stills_decisions.parquet` (every
  still with its reasons), `flagged_ids.csv`, `MANIFEST.json` (inputs and checksums, vendor policy, waterfall,
  counts) and `build_checks.json`.
- **Checks:** before the folder is published, the build runs the trainer's exclusion check and
  `stills_check.verify_stills_dir` on it. The trainer runs both again at every start, so a stills manifest that holds
  an excluded vendor or patient, or that changed after its build, stops the run. An image row in any other
  manifest also stops the run. The run folder gets `stills_check.json`, and `run_record.jsonl` records the share,
  the vendor list and the checksum of the stills `MANIFEST.json`.
- **How a still is trained:** `VideoDataset` reads an image row as one frame repeated to the clip length, so a still
  is a static 16-frame clip that goes through the same augmentation, masks and loss as a video clip. The masks span
  the whole clip in time, so a masked region is hidden in every frame and the static frames cannot be used to copy
  it. The image branch of upstream V-JEPA 2.1 (`img_data`: separate image ranks, a tubelet-1 patch embedding) is not
  used: it cannot run with the feature monitor, and the frozen evaluations encode stills as repeated frames.
- **Share:** `snippet --share` sets the stills' share of the drawn samples through `datasets_weights`. Weights make
  the loader sample with replacement. With `--video-snippet` (view families) the families share the rest in their own
  proportions.
- **Mask tokens:** with two manifests the predictor holds `len(mask) x 2` mask tokens. It uses only token 0 when
  every manifest has the same clip length, so the extra tokens change nothing for a scratch run. Its cooldown
  builds the same model from the same `data` section.

## 5. Resolve the configs

**First arm:** `pretrain-v2-scratch-od4-16f-8fps-lr2e-4.yaml` (scratch, `n_output_distillation` 4, LR 2e-4).
**Control arm:** `pretrain-v2-scratch-od1-16f-8fps-lr4.4e-5.yaml` (the production recipe). Both have a matching
`cooldown-v2-*` config. The 32-frame arms (`32f-25fps`, stride 1, and `32f-12fps`, stride 2) are resolved here only
for the smoke run in step 7.

These keys need a value:

| Key | Stage | Value |
|---|---|---|
| `folder` | both | `$R/runs/{pretrain,cooldown}/v2-<arm>` |
| `data.exclusion_list` | both | `$R/exclusion/v1/exclusion_patients.csv` |
| `data.datasets` | both | `$R/manifests_v1/train.csv`, or, for view-balanced sampling, the snippet's `datasets` + `datasets_weights` + `dataset_fpcs` (16f or 32f snippet to match the arm) |
| `diagnostics.monitor.clips` / `.labels` | both | `$R/monitor/v1/monitor_clips.csv` / `monitor_labels.csv` |
| `meta.wandb_project` / `meta.wandb_entity` | both | private W&B names (the trainer refuses the `your_...` placeholders; null turns W&B off) |
| `optimization.anneal_ckpt` | cooldown | `$R/runs/pretrain/v2-<arm>/latest.pth.tar` |
| `meta.init_checkpoint` | continued arms only | already set to the published checkpoint name; give its full path (not used by the scratch arms) |

The cooldown must use the same `data` section as its pretraining. The script below takes care of that:

```bash
V2_WANDB_PROJECT=<project> V2_WANDB_ENTITY=<entity> V2_VIEW_BALANCED=1 $PY - <<'EOF'
import os

import yaml

R = "<private retrain folder>"
REPO = "<this repository>"
M = f"{R}/manifests_v1"
BALANCED = {"1": True, "0": False}[os.environ["V2_VIEW_BALANCED"]]
ARMS = ("scratch-od4-16f-8fps-lr2e-4", "scratch-od1-16f-8fps-lr4.4e-5",
        "scratch-od4-32f-25fps-lr2e-4", "scratch-od4-32f-12fps-lr2e-4")
os.makedirs(f"{R}/configs", exist_ok=True)
for stage in ("pretrain", "cooldown"):
    for arm in ARMS:
        name = f"{stage}-v2-{arm}.yaml"
        with open(f"{REPO}/configs/train_2_1/vitb16/{name}") as f:
            cfg = yaml.safe_load(f)
        data, monitor = cfg["data"], cfg["diagnostics"]["monitor"]
        cfg["folder"] = cfg["folder"].replace("/your_folder", f"{R}/runs")
        data["exclusion_list"] = f"{R}/exclusion/v1/exclusion_patients.csv"
        if BALANCED:
            with open(f"{M}/datasets_snippet_{data['dataset_fpcs'][0]}f.yaml") as f:
                data.update(yaml.safe_load(f))
        else:
            data["datasets"] = [f"{M}/train.csv"]
        monitor["clips"] = f"{R}/monitor/v1/monitor_clips.csv"
        monitor["labels"] = f"{R}/monitor/v1/monitor_labels.csv"
        cfg["meta"]["wandb_project"] = os.environ["V2_WANDB_PROJECT"]
        cfg["meta"]["wandb_entity"] = os.environ["V2_WANDB_ENTITY"]
        if stage == "cooldown":
            cfg["optimization"]["anneal_ckpt"] = cfg["optimization"]["anneal_ckpt"].replace("/your_folder", f"{R}/runs")
        left = [v for v in yaml.safe_dump(cfg).split() if "your_" in v]
        assert not left, (name, left)
        with open(f"{R}/configs/{name}", "x") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
EOF
```

This script was checked on a scratch copy with a synthetic snippet. Whether to use view-balanced sampling
(`V2_VIEW_BALANCED`) is still open; see the notes at the end of this document.

## 6. Calibrate the monitor on the old checkpoints

Run the feature monitor on an archive production run. Its curve gives the reference for the v2 curves and can be
compared with that run's frozen-probe results.

```bash
RUN=<production run name>
C=$PROD/runs/cooldown/$RUN
torchrun --nproc_per_node=4 -m app.vjepa_2_1.run_monitor_offline \
    --config $PROD/configs/<its pretraining config>.yaml --ipe <its updates per epoch> \
    --fps 8 --frames 16 --temporal-padding black --square none \
    --clips $R/monitor/v1/monitor_clips.csv --labels $R/monitor/v1/monitor_labels.csv \
    --exclusion $R/exclusion/v1/exclusion_patients.csv \
    --train-manifest $ARCHIVE/manifests/<its training manifest>.csv \
    $(for e in <its saved pretraining epochs>; do
        echo --checkpoint $PROD/runs/pretrain/$RUN/e$e.pth.tar; done) \
    --checkpoint $PROD/runs/pretrain/$RUN/latest.pth.tar@<pretraining updates> \
    --checkpoint $C/e10.pth.tar@<step> ... --checkpoint $C/latest.pth.tar@<pretraining + cooldown updates> \
    --out $R/monitor_calibration/$RUN
```

- **Steps:** a cooldown restarts its epoch count, so cooldown checkpoints carry an explicit `@STEP` (pretraining
  updates + cooldown updates). Leave out an `e<N>` that is the same epoch as the cooldown `latest`.
- **Outputs:** `offline_monitor.csv`, `banks/`, `run.json`. A restart skips the steps already in the CSV.
- **Runtime:** *not measured.*
- **Not verified:** whether every production checkpoint loads strictly into the model built from
  its pretraining config. The runner stops if one does not.

## 7. One-GPU smoke run (step time, loader throughput, GPU memory)

Make short copies of the resolved pretraining configs: 300 updates, W&B off, a monitor evaluation every 100
updates, and no `e<N>` checkpoints.

```bash
$PY - <<'EOF'
import os

import yaml

R = "<private retrain folder>"
os.makedirs(f"{R}/smoke/configs", exist_ok=True)
for arm in ("scratch-od4-16f-8fps-lr2e-4", "scratch-od1-16f-8fps-lr4.4e-5",
            "scratch-od4-32f-25fps-lr2e-4", "scratch-od4-32f-12fps-lr2e-4"):
    with open(f"{R}/configs/pretrain-v2-{arm}.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["folder"] = f"{R}/smoke/{arm}"
    cfg["optimization"].update(ipe=100, epochs=3)
    cfg["meta"].update(wandb_project=None, wandb_entity=None, save_every_freq=-1)
    cfg["diagnostics"]["monitor"]["every_steps"] = 100
    with open(f"{R}/smoke/configs/pretrain-{arm}.yaml", "x") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
EOF
for arm in scratch-od4-16f-8fps-lr2e-4 scratch-od1-16f-8fps-lr4.4e-5 scratch-od4-32f-25fps-lr2e-4 scratch-od4-32f-12fps-lr2e-4; do
    $PY -m app.main --fname $R/smoke/configs/pretrain-$arm.yaml --devices cuda:0 > $R/smoke/$arm.log 2>&1
done
```

- **Read off:**
  - `log_r0.csv` (`iter-time(ms)`, `gpu-time(ms)`, `dataload-time(ms)`).
  - The memory figure in the periodic log line (`torch.cuda.max_memory_allocated`, MB).
  - The monitor time in `monitor.csv`.
- **Loader:** if `dataload-time` is a large share of `iter-time`, the loader limits throughput (16 workers per GPU).
- **32-frame arms:** at batch 64 per GPU their memory has *not been measured*. If they run out of memory, lower
  `data.batch_size` in the smoke copy to find the largest batch that fits before deciding on the real batch and GPU
  count.
- **Runtime:** about 300 × the step time per arm, plus startup and the monitor evaluations. Delete `$R/smoke/`
  afterwards: each folder holds a `latest.pth.tar` of about 1.65 GB.

## 8. First arm, then the control arm (4 GPUs each)

```bash
$PY -m app.main --fname $R/configs/pretrain-v2-scratch-od4-16f-8fps-lr2e-4.yaml \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 > $R/logs/pretrain-v2-scratch-od4-16f-8fps-lr2e-4.log 2>&1
$PY -m app.main --fname $R/configs/pretrain-v2-scratch-od1-16f-8fps-lr4.4e-5.yaml \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 > $R/logs/pretrain-v2-scratch-od1-16f-8fps-lr4.4e-5.log 2>&1
```

Create `$R/logs` first. Each run writes the following to its `folder`:

- `run_record.jsonl`: commit, config and manifest checksums, monitor file checksums, colour-fix setting.
- `exclusion_check.json` and `monitor_exclusion_check.json`.
- `diagnostics.csv` and `monitor.csv`.
- `latest.pth.tar`, plus `e<N>.pth.tar` every 2,000 steps.

A rerun resumes from `latest.pth.tar`. **Runtime:** 40,000 × the step time measured in step 7.

**Two GPUs.** An arm can run on 2 GPUs with 128 clips per GPU instead of 4 × 64: the same global batch of 256, the
same run folder and W&B run name. The stills arm ran this way, with
`configs/train_2_1/vitb16/pretrain-v2-scratch-od4-16f-8fps-lr2e-4-stills10-2gpu.yaml` and
`cooldown-v2-scratch-od4-16f-8fps-lr2e-4-stills10-2gpu.yaml` (the cooldown with `diagnostics.monitor.at_start: false`:
its starting point is the last pretraining checkpoint, already measured by the pretraining monitor). Launch with
`--devices cuda:0 cuda:1`.

## 9. Cooldowns

```bash
$PY -m app.main --fname $R/configs/cooldown-v2-scratch-od4-16f-8fps-lr2e-4.yaml \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 > $R/logs/cooldown-v2-scratch-od4-16f-8fps-lr2e-4.log 2>&1
$PY -m app.main --fname $R/configs/cooldown-v2-scratch-od1-16f-8fps-lr4.4e-5.yaml \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 > $R/logs/cooldown-v2-scratch-od1-16f-8fps-lr4.4e-5.log 2>&1
```

Each cooldown resumes its pretraining `latest.pth.tar` and runs 6,000 steps.

## 10. Offline monitor scoring and frozen-probe selection

Run the monitor on the saved v2 checkpoints with the **v2** preprocessing: fps 8, 16 frames, cycle padding, square
resize. Pretraining checkpoints are `e5` … `e100` (epoch × 400 updates). The cooldown `latest` is step
40,000 + 6,000.

```bash
A=v2-scratch-od4-16f-8fps-lr2e-4
torchrun --nproc_per_node=4 -m app.vjepa_2_1.run_monitor_offline \
    --config $R/configs/pretrain-$A.yaml --ipe 400 \
    --fps 8 --frames 16 --temporal-padding cycle --square resize \
    --clips $R/monitor/v1/monitor_clips.csv --labels $R/monitor/v1/monitor_labels.csv \
    --exclusion $R/exclusion/v1/exclusion_patients.csv \
    $(for e in $(seq 5 5 100); do echo --checkpoint $R/runs/pretrain/$A/e$e.pth.tar; done) \
    --checkpoint $R/runs/cooldown/$A/latest.pth.tar@46000 \
    --out $R/monitor_offline/$A
```

The monitor tracks trends; it does not select a checkpoint. Selection uses frozen probes on **validation** only.
Each probe is launched with `$PY -m evals.main --fname <probe config> --devices cuda:0 cuda:1 cuda:2 cuda:3`. Start
from `configs/eval/vitb16/lvef-a4c-224px-16f-loop-square.yaml` and `study_multitask-loop-square.yaml`: they read
clips with `temporal_padding: cycle` and `square: resize`, as the encoder saw them. Fill their `/your_...` paths and
set `model_kwargs.checkpoint` to the checkpoint being probed. The protocol is in `docs/study_multitask_probe.md`.
Which checkpoints to probe, which probes to use, and the probe clip settings for the 32-frame arms are open. The test
split stays untouched until the selection protocol is frozen.

## Notes and open points

- **View-balanced sampling.** `DistributedWeightedSampler` draws with replacement (`numpy` `choice(..., replace=True)`),
  seeded with `seed + epoch`. Every rank draws the same global list and keeps its own share. One sampler pass draws
  as many clips as the dataset holds, so `len(loader)` = clips / (GPUs × batch). The v2 configs set `ipe: 400`, so
  an "epoch" is 400 updates, not one pass. The trainer creates a new loader iterator whenever a pass runs out. Under
  weighting, some clips are seen several times and others never in a pass.
- **Mask tokens grow with the number of manifests.** `app/vjepa_2_1/train.py` builds the predictor with
  `num_mask_tokens = len(mask) × len(dataset_fpcs)`. With the 10 family manifests that is 20 tokens instead of 2.
  The extra tokens are unused, which is harmless for scratch arms. But a continued arm (`init_checkpoint`, loaded
  strictly) cannot be view-balanced until this is changed (for example to count distinct frame counts).
- **Validation-only scoring.** `evals.video_classification_frozen.score_validation` (used by the production run)
  scores a finished probe's selected epoch and head on the validation split without reading the test split.
