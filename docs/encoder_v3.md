# Encoder v3: view-family manifests at 12 fps, 2-frame stills, and a predictor-conditioning arm

Encoder v3 is the v2 stills recipe (`pretrain-v2-scratch-od4-16f-8fps-lr2e-4-stills10.yaml`, see
[encoder_retrain_v2.md](encoder_retrain_v2.md)) with three changes, and a loss weighting that keeps the stills at
their v2 share. The optimisation, masks, model, loss terms, monitor and collapse guard are those of v2.

| Piece | v2 stills10 | v3 | Keys |
|---|---|---|---|
| Video sampling | one manifest (`train.csv`), each clip drawn alike | ten view-family manifests, each weighted by its natural share (s5 clip count): the same video mix as v2 | `data.datasets`, `data.datasets_weights` |
| Stills | a static 16-frame clip, same clip length as the videos | a static 2-frame clip: one tubelet, its own clip length | `data.dataset_fpcs: [16, ..., 16, 2]`, `data.stills.frames: 2` |
| Clip sampling | 8 fps, whole frame steps, `cycle` padding | exact 12 fps (fractional frame steps), `cycle` padding as v2 | `data.fps: 12`, `data.fractional_frame_step: true` (`data.temporal_padding: cycle` unchanged) |
| Loss over clip lengths | one clip length | each clip-length group weighted by its share of the batch's clips | `loss.group_weighting: samples` |
| Predictor conditioning (ablation arm only) | none | view, acquisition and clip-kind embeddings in the predictor | `model.predictor_conditioning` |

Every command is run by hand. All outputs hold patient identifiers or paths, so they go under a private folder (`$R`
below), never inside the repository. The paths are placeholders.

## Configs

| Config | Arm |
|---|---|
| `configs/train_2_1/vitb16/pretrain-v3-scratch-od4-16f-12fps-viewbal-stills2f.yaml` | v3 |
| `configs/train_2_1/vitb16/cooldown-v3-scratch-od4-16f-12fps-viewbal-stills2f.yaml` | its cooldown |
| `configs/train_2_1/vitb16/pretrain-v3-scratch-od4-16f-12fps-viewbal-stills2f-predtok.yaml` | v3 + predictor tokens |
| `configs/train_2_1/vitb16/cooldown-v3-scratch-od4-16f-12fps-viewbal-stills2f-predtok.yaml` | its cooldown |
| `configs/train_2_1/vitb16/pretrain-v3-scratch-od4-16f-12fps-viewbal-stills2f-40k.yaml` | v3, first 40,000 updates |
| `configs/train_2_1/vitb16/cooldown-v3-scratch-od4-16f-12fps-viewbal-stills2f-40k.yaml` | its cooldown (from `e100`) |
| `configs/train_2_1/vitb16/pretrain-v3-scratch-od4-16f-12fps-viewbal-stills2f-predtok-40k.yaml` | v3 + predictor tokens, first 40,000 updates |
| `configs/train_2_1/vitb16/cooldown-v3-scratch-od4-16f-12fps-viewbal-stills2f-predtok-40k.yaml` | its cooldown (from `e100`) |

Append `-80k` in place of `-40k` for the paired 80,000-update experiment and cooldowns from `e200`.
The `-40k` configs are the first 40,000 updates of each arm (see "40,000 updates" below).

`tests/utils/test_vjepa_2_1_encoder_v3.py` checks that v3 differs from the v2 stills10 configs only in the data keys
above, `loss.group_weighting` (and the names), that the `-predtok` arm differs from v3 only in `model.predictor_conditioning`, and that each
cooldown keeps the data, masks and model of its pretraining.

The family weights in the shipped v3 configs are placeholders (equal shares). The resolve step (step 4) replaces
them with the natural shares written in step 2. With natural weights each video clip is drawn as often as in v2
(where `train.csv` was one manifest), so the sampling is NOT view-balanced; the family manifests keep the choice open
(sqrt(n) weights, `datasets_snippet_16f.yaml` of the build, would balance it). The `viewbal` in the config names
refers to the family manifests, not to the weights.

## Inputs

As for v2 (see the Inputs of [encoder_retrain_v2.md](encoder_retrain_v2.md)). The predictor-conditioning arm also
needs the s5 view labels, the archive per-video table with its acquisition columns, and the stills' `mode` column.

```bash
PY=<python of the training environment>
REPO=<this repository>
R=<private retrain folder>
ARCHIVE=<private archive folder>
cd $REPO
export ECHOJEPA_STILLS_VENDOR_POLICY=/your_private/stills_vendor_policy.json  # also set when training
```

## 1. Video manifests with view families

Run steps 1-4 of [encoder_retrain_v2.md](encoder_retrain_v2.md). `build` with
`--families configs/data/pretrain_view_families_v2.yaml --frames-per-clip 16` writes one `train_<family>.csv` per
family and `datasets_snippet_16f.yaml` (their `datasets`, sqrt(n) `datasets_weights` and `dataset_fpcs`). A v2
build can be reused as it is (copied unchanged, with its checksums checked against its `provenance.json`); the
manifests do not depend on the frame rate.

## 2. Stills manifest and the data snippet

Build the stills folder as in step 4b of the v2 document (or reuse v2's). Write a video snippet with the NATURAL
family weights (each family's clip count, i.e. the rows of its manifest), then the v3 data keys:

```bash
$PY - <<'EOF'
import yaml

M = "<private retrain folder>/manifests_v1"
families = ["plax", "psax", "apical_4c", "apical_5c", "apical_2c", "apical_3c", "rv_inflow", "subcostal",
            "suprasternal", "other"]   # configs/data/pretrain_view_families_v2.yaml
paths = [f"{M}/train_{f}.csv" for f in families]
counts = [sum(1 for _ in open(p)) for p in paths]
with open(f"{M}/datasets_snippet_16f_natural.yaml", "x") as f:
    yaml.safe_dump({"datasets": paths, "datasets_weights": counts, "dataset_fpcs": [16] * len(paths)}, f,
                   sort_keys=False)
EOF
$PY data/retrain_stills.py snippet --stills-manifest $R/stills_v1/stills.csv --share 0.1 \
    --video-snippet $R/manifests_v1/datasets_snippet_16f_natural.yaml --still-frames 2 \
    --out $R/stills_v1/snippet_v3.yaml
```

The snippet holds `datasets` (the ten families, then the stills), `datasets_weights` (the stills get 10%, the
families share the rest in proportion to their clip counts), `dataset_fpcs` (`16` per family, `2` for the stills)
and `stills` with `frames: 2`. Without `--still-frames` the snippet is the v2 one.

## 3. Conditioning labels (the `-predtok` arm only)

```bash
$PY data/retrain_conditioning.py \
    $(for f in $R/manifests_v1/train_*.csv; do echo --manifest $f; done) --manifest $R/stills_v1/stills.csv \
    --views $R/manifests_v1/clips.parquet --acquisition $ARCHIVE/manifests/videos.parquet \
    --stills-kept $R/stills_v1/stills_kept.parquet --out $R/conditioning_v1
```

- **Output:** `conditioning.csv` (`path, view, acquisition, source_view, kind`, one row per manifest row) and
  `MANIFEST.json` (input checksums, counts per manifest, view and acquisition).
- **Views:** the `view` column of the build's `clips.parquet` (the s5 labels the families were cut from), merged to
  the 20 parent classes s5 is deployed at. Stills and clips without a label are `unknown`.
- **Acquisition:** for videos, the effective acquisition category of the archive table (`effective_acq_category`
  in `data/build_manifests.py`: the rule of the B-mode arm and the probes; an unvalidated B-mode is `unknown`). For
  stills, their `mode` as the still table writes it: `CW` and `PW_TDI` are `spectral_doppler`, `MMODE` is `mmode`.
- **Checks:** a view or acquisition name outside the vocabularies stops the build. The build prints, per manifest,
  the share of rows with a known view and with a known acquisition, and stops when a manifest with video rows has
  no known view, or any manifest has no known acquisition: every manifest row is written to the table, so a path
  written differently in `--views`, `--acquisition` or `--stills-kept` would otherwise give all-`unknown` ids
  without any error. A stills manifest needs no known view (the view classifier labels clips, not stills).
  `--allow-unknown-manifests` builds anyway (recorded in `MANIFEST.json`). The trainer's reader is run on the table
  before it is published.
- **Clip kind** (`video` or `still`) is not in the table: the loader takes it from each row's file extension.

## 4. Resolve the configs

```bash
V3_WANDB_PROJECT=<project> V3_WANDB_ENTITY=<entity> $PY - <<'EOF'
import os

import yaml

R = "<private retrain folder>"
REPO = "<this repository>"
NAME = "v3-scratch-od4-16f-12fps-viewbal-stills2f"
with open(f"{R}/stills_v1/snippet_v3.yaml") as f:
    snippet = yaml.safe_load(f)
os.makedirs(f"{R}/configs", exist_ok=True)
for stage in ("pretrain", "cooldown"):
    for arm, length in [(a, n) for a in ("", "-predtok") for n in ("", "-40k", "-80k")]:
        name = f"{stage}-{NAME}{arm}{length}.yaml"
        with open(f"{REPO}/configs/train_2_1/vitb16/{name}") as f:
            cfg = yaml.safe_load(f)
        data, monitor = cfg["data"], cfg["diagnostics"]["monitor"]
        cfg["folder"] = cfg["folder"].replace("/your_folder", f"{R}/runs")
        data["exclusion_list"] = f"{R}/exclusion/v1/exclusion_patients.csv"
        assert snippet["stills"]["frames"] == 2 and snippet["dataset_fpcs"][-1] == 2
        data.update(snippet)  # datasets, datasets_weights, dataset_fpcs, stills (replaces the placeholder weights)
        monitor["clips"] = f"{R}/monitor/v1/monitor_clips.csv"
        monitor["labels"] = f"{R}/monitor/v1/monitor_labels.csv"
        cfg["meta"]["wandb_project"] = os.environ["V3_WANDB_PROJECT"]
        cfg["meta"]["wandb_entity"] = os.environ["V3_WANDB_ENTITY"]
        if arm:
            cfg["model"]["predictor_conditioning"]["labels"] = f"{R}/conditioning_v1/conditioning.csv"
        if stage == "cooldown":
            cfg["optimization"]["anneal_ckpt"] = cfg["optimization"]["anneal_ckpt"].replace("/your_folder", f"{R}/runs")
        left = [v for v in yaml.safe_dump(cfg).split() if "your_" in v]
        assert not left, (name, left)
        with open(f"{R}/configs/{name}", "x") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
EOF
```

A cooldown must use the data section of its pretraining; the script gives both the same snippet.

## 5. One-GPU smoke run

As step 7 of the v2 document, on the two resolved pretraining configs (300 updates, W&B off). In addition to step
time, loader throughput and memory, check in the log:

- the `masks:` field of the periodic log line: the share of each clip length in the batch, about `16: 0.9, 2: 0.1`;
- `Stills check passed`, and `stills_check.json` with `frames: 2`;
- for `-predtok`: the `Predictor conditioning views20_acq5_kinds2_v2` lines, one per manifest: rows, rows found in
  the labels table, rows with a known view, rows with a known acquisition, stills. The trainer refuses a manifest
  none of whose rows is in the table, and a manifest with video rows none of which has a known view; a stills
  manifest may have no known view. Low known counts mean the table was built for other manifests or from label
  sources that name the clips differently. The same counts, per view and acquisition, are in
  `predictor_conditioning.json`, with the vocabularies and the table's checksum;
- `run_record.jsonl`: `clip_sampling` (`fps: 12`, `fractional_frame_step: true`, `temporal_padding: cycle`,
  `dataset_fpcs`), `stills.frames: 2`, `loss_group_weighting: samples` and, for `-predtok`,
  `predictor_conditioning`.

With `cycle` padding, as in v2, every frame is real: `data/valid_token_frac` stays 1 and
`data/batch_padded_frame_frac` 0; `data/recycled_frame_frac` and `data/loop_junctions_per_clip` show how often short
videos were looped.

## 6. Pretraining and cooldown

For the 80k comparison use the loop below as written. Set `length=-40k` for 40k or `length=""` for 160k.
The three lengths share each arm's pretraining directory and resume its latest checkpoint. Check the directory
before starting a fresh run. Run only one length per arm at a time. Continue from uncooled pretraining weights.

```bash
set -e
length=-80k
mkdir -p $R/logs
for arm in "" -predtok; do
    A=v3-scratch-od4-16f-12fps-viewbal-stills2f${arm}${length}
    $PY -m app.main --fname $R/configs/pretrain-$A.yaml --devices cuda:0 cuda:1 cuda:2 cuda:3 \
        > $R/logs/pretrain-$A.log 2>&1
    $PY -m app.main --fname $R/configs/cooldown-$A.yaml --devices cuda:0 cuda:1 cuda:2 cuda:3 \
        > $R/logs/cooldown-$A.log 2>&1
done
```

**Two GPUs.** As for v2: `tasks_per_node: 2` and `data.batch_size: 128` keep the global batch of 256 (same run folder
and W&B run name).

### Paired 80k comparison

Both arms train for 200 epochs of 400 updates. Save every 50 epochs, including `e100.pth.tar` (40k)
and `e200.pth.tar` (80k). Each separate 15-epoch cooldown reads its own arm's fixed `e200.pth.tar`
and writes `e15.pth.tar` under `cooldown/<arm>-80k`.

Check that both arms agree at update zero. Average the five monitor readings at 36–40k for the interim
comparison and 76–80k for the primary comparison, spaced 1,000 updates apart. Report plain minus conditioned
view ridge accuracy alongside balanced accuracy, EF ridge and kNN MAE, view kNN accuracy and effective rank.
Track gradient spikes and rank drops throughout. Evaluate the two frozen cooled encoders with identical
validation splits, probe seeds and 12 fps preprocessing. Compare EF MAE, mean study AUROC and mean standardized
MAE to assess downstream usefulness. Keep the test split held out.

## v3 vs v3 + predictor tokens

The ablation: the same run with and without view, acquisition and clip-kind tokens in the predictor.

| Arm | Pretraining | Cooldown |
|---|---|---|
| v3 | `pretrain-v3-scratch-od4-16f-12fps-viewbal-stills2f.yaml` | `cooldown-v3-scratch-od4-16f-12fps-viewbal-stills2f.yaml` |
| v3 + predictor tokens | `pretrain-v3-scratch-od4-16f-12fps-viewbal-stills2f-predtok.yaml` | `cooldown-v3-scratch-od4-16f-12fps-viewbal-stills2f-predtok.yaml` |

At 40,000 updates the pairs are `pretrain-...-40k.yaml` / `pretrain-...-predtok-40k.yaml` and their `cooldown-...-40k`
configs. The plain v3 arm at the same seed and length is the control of the predictor-token arm: v2 differs from both
in the clip rate, the stills' clip length and the loss weighting of the clip lengths, so a v2 number is not a control
for the ablation.

The two arms differ only in `model.predictor_conditioning` (unknown_prob 0.3) and their folder and run names:
same seed, data, masks, loss, schedule and length (`tests/utils/test_vjepa_2_1_encoder_v3.py` enforces it). Resolve
both from the same snippet (step 4). The same seed does not give the same batches: with `in_order: false` and several
loader workers the batch order depends on worker timing, so two runs of one config differ too. A difference between
the arms smaller than that run-to-run spread is not an effect of the conditioning.

**Monitor.** The feature monitor scores the encoders only (`FeatureMonitor.evaluate(target_encoder, encoder, step)`:
the teacher for the clip bank and the probes, the student for LiDAR); the predictor, and so the conditioning ids,
never enter it. Both arms are scored identically on the same clip set. Compare, at the same update counts:

- `probe/ef_ridge_mae`, `probe/ef_knn_mae` (EF);
- `probe/view_ridge_acc`, `probe/view_ridge_bacc` (view ridge classifier: how much view information the encoder
  keeps, the stated risk of the conditioned arm) and `probe/view_knn_acc`, `probe/view_knn_bacc` (view kNN);
- `rankme` (effective rank of the clip bank), with `lidar` and `token_effective_rank` as checks.

The columns are those of `monitor.csv` (W&B: `monitor/<column>`). The view probe scores the classes of the monitor
set's `view` column. To score the 20 parent classes s5 is deployed at, build the monitor set with
`data/build_pretrain_monitor.py --views <s5 labels> --view-parents`. Use one monitor set for both arms (and for v2,
if v2 is compared too). The monitor reads its clips at the run's own clip sampling: a v3 run reads them at an exact
12 fps, a v2 run read them at 8 fps with whole frame steps. The probe definitions and the clip set are the same, the
input clips are not, so a v3-vs-v2 monitor difference mixes the encoder with the clip rate; between the two v3 arms
it does not.

**Then the reference study probe** on validation only: the flat-RoPE, view-balanced study probe
(`docs/study_multitask_probe.md`): start from `configs/eval/vitb16/study_multitask-loop-square.yaml` and set
`classifier.study_use_rope: true` (flat RoPE) and `data.sampling_mode: view_balanced`. For v3 encoders read the
clips as they were trained: `fps: 12` with `fractional_frame_step: true` (drop `frame_step`),
`temporal_padding: cycle` (as that config already has) and `square: resize` (docs/frame_sampling.md). Probe the cooled checkpoint of each arm (and, optionally, the raw one), with the same
probe seeds. Select on validation metrics, never on the training loss; the test split stays untouched until the
selection protocol is frozen.

## Training length

The pretraining configs run 160,000 updates (`epochs: 400` x `ipe: 400`); the cooldown is a separate 6,000-update
run from the checkpoint chosen on validation. Both arms have the same length, seed and data.

**Which schedules depend on the planned length.** The trainer builds the LR schedule (`WarmupCosineSchedule`), the
weight-decay schedule (`CosineWDSchedule`) and the EMA momentum ramp over `ipe_scale x epochs x ipe` updates. In the
v3 configs (as in v2) each of them is flat after warmup: `lr == final_lr` (2e-4), `weight_decay ==
final_weight_decay` (0.04) and `ema[0] == ema[1]` (0.99925), so their values do not depend on `epochs` or
`ipe_scale`. The LR warmup (`warmup: 10` epochs = 4,000 updates) and the context-loss ramp (`lambda_start_iter` /
`lambda_end_iter`: 2,000-4,000) are absolute steps. A run stopped at update N therefore holds the same state as a
longer run at update N (`tests/utils/test_vjepa_2_1_encoder_v3.py` checks the schedules for 160,000 and 320,000
updates). What `epochs` does decide: where the loop stops, and the e<N> checkpoints (`save_every_freq: 5` = every
2,000 updates, about 1.7 GB each: 80 files per arm at 160,000). Do not set `lr != final_lr` or `ema[0] != ema[1]`
in an arm that may be extended: their decay would then follow the planned length and jump when it changes.

**Keep going past 160,000** (no schedule jump):

1. Copy the resolved pretraining config and raise only `optimization.epochs` (e.g. 600 = 240,000 updates). Keep the
   run folder and the W&B run name: the trainer resumes `latest.pth.tar`, replays the schedules and the mask
   counter, and continues the same W&B run and `monitor.csv`.
2. Relaunch. The resume checks refuse a changed clip sampling, clip-length order or predictor conditioning.
3. What differs from one uninterrupted run: the data order and the random streams restart at the resume (sampling
   with replacement, same mix), the collapse guard's running peak restarts, and with `-predtok` the dropout draws
   restart.

`configs/train_2_1/vitb16/extensions/` holds the v2 example (40,000 -> 160,000, same folder, only `epochs` changed).

**40,000 updates.** The `-40k` pretraining configs are their 160,000-update configs with `optimization.epochs: 100`
(40,000 updates, the length of the first v2 run) and `meta.save_every_freq: 25` (e25, e50, e75, e100: four 1.7 GB
files and `latest.pth.tar` per arm, instead of twenty). They keep the run folder and the W&B run name of the
160,000-update config, so launching the 160,000-update config afterwards resumes the 40,000-update run and continues
it, as the v2 extension did (the 160,000-update config then writes an e<N> every 2,000 updates again). The schedules
above do not depend on the length, so the 40,000-update state is the one the 160,000-update run has at update 40,000
(`TestV3FortyK` checks the LR, weight decay and EMA traces). The `-40k` cooldowns cool down `e100.pth.tar`, not
`latest.pth.tar` (which moves on if the run is extended), into their own folders (`cooldown/<arm>-40k`), and keep
`e15.pth.tar` and `latest.pth.tar` only (`save_every_freq: 15`).

**Choosing the checkpoint to cool down.** The monitor is a trend signal on training-split patients, never the
selection: use it to see whether the run still improves and to shortlist e<N> checkpoints, then decide with the
frozen probes on the validation split.

1. Watch `monitor.csv` (and `monitor/*` in W&B) every 1,000 updates: `probe/ef_ridge_mae` and `probe/ef_knn_mae`
   (lower is better), `probe/view_knn_acc` / `probe/view_knn_bacc` (higher), `rankme` and `lidar` (higher, and not
   collapsing), `drift_cosine` (how much the features still move). The plateau notice (`monitor/plateau`, one W&B
   alert) fires when none of `rankme`, `probe/ef_ridge_mae` improved by 1% over 5 evaluations; it never stops the
   run.
2. Keep going while these still improve; when they have flattened, probe a few e<N> around and after the best
   monitor values with the frozen probes on validation (step 10 of the v2 document).
3. Cool down from the chosen checkpoint: set `optimization.anneal_ckpt` of the cooldown config to that
   `e<N>.pth.tar` (or `latest.pth.tar`), in a NEW cooldown folder for each candidate. Compare raw and cooled on
   validation.

**Time estimate.** Wall time = updates x seconds per update (+ the monitor evaluations: number of evaluations x
seconds per evaluation, `seconds` in `monitor.csv`). Read the seconds per update from the smoke run of step 5
(`iter-time(ms)` in `log_r0.csv`, averaged after the first few hundred updates); it depends on the GPUs and on the
host's load (data loading, `dataload-time(ms)`). Two arms on the same GPUs run one after the other.

## Loss weighting of the clip-length groups (`loss.group_weighting`)

The mask collator splits a batch into one group per clip length, and the predictor runs once per (group, mask).
Upstream's loss (`equal`, the default) is the plain mean of these terms: every group weighs the same, whatever its
number of clips. In v2 the stills had the videos' clip length, so they were in the videos' group and weighed their
share of the clips, about 10%. In v3 the 2-frame stills form their own group: with `equal` they would weigh as much
as all the videos together, about half of the prediction and context losses (about 9 times a video, per sample),
and a group holding a single still would weigh as much as the 63 videos of its batch.

`samples` weighs each group by its share of the batch's clips (58 videos and 6 stills: 58/64 and 6/64); within a
group the masks are averaged as before. With a single group both settings run the same code and give the same loss
bit for bit, so every earlier config is unchanged. The setting applies to the prediction loss, the context loss and
the logged per-level losses (`loss_pred_level*`); the anchor loss of continued pretraining (unused in v3) keeps the
upstream average. It is recorded in `run_record.jsonl` (`loss_group_weighting`). Like the other `loss` keys it is
not checked at a resume or cooldown; the shipped cooldowns keep their pretraining's value.

## Predictor tokens: how the arm works

- **Where.** The predictor adds three learned vectors to every token of a sample, context and mask tokens alike,
  after its input projection (the place of the existing modality embedding): one for the clip's view, one for its
  acquisition, one for its kind (a video clip or a still: the PI's "B-mode, B-mode with colour, or single still
  frame" is the acquisition plus the kind). The encoder and the EMA target never see them, so an encoder checkpoint of this arm is used
  downstream exactly like one of v3. Extra tokens were not used: the predictor derives RoPE positions from the mask
  indices, so a token without a position would need its own handling in every block, and it would change the
  sequence layout of the context and target split.
- **Vocabularies** (`src/datasets/utils/clip_conditioning.py`, version `views20_acq5_kinds2_v2`):
  - views: the 20 parent classes the s5 view classifier is deployed at (`app/radar/ontology.py` `VIEWS`). Every
    other class name maps to its parent through `evals/view_classifier/classes.py`, the one definition of the view
    classes in the repository: `PARENT` (PSAX levels, PLAX_ZOOM_AV) and `FORM_EXTRAS` (A4C_RV -> A4C,
    PLAX_ZOOM_MV -> PLAX_ZOOM, RVOT -> PSAX, AORTA_ASC -> OTHER, SUBCOSTAL_4C and SUBCOSTAL_IVC -> SUBCOSTAL). s5
    never outputs RVOT, AORTA_ASC or PLAX_ZOOM_MV (merged or blocked), so these parents matter only for other labels;
  - acquisitions: the acquisition-index categories `bmode`, `color_flow`, `spectral_doppler`, `mmode`, `other`;
  - kinds: `video`, `still`.

  Each has a last id, `unknown`. They are fixed in code; checkpoints and the run record keep them.
- **Start.** The tables start at zero and are created without drawing random numbers: the arm's other weights are
  initialised exactly as v3's, and its predictor starts as v3's.
- **Dropout.** In each step each of the three ids of each sample is replaced by `unknown` with probability
  `unknown_prob` (0.3), independently. The draws come from a generator of their own, seeded from (`meta.seed`,
  rank), so the ranks drop different ids and no other random stream changes; it is not saved, so a resumed run
  restarts the same sequence of draws (paired with other batches). Rows without a label are `unknown`.
- **Data path.** With the option, `VideoDataset` returns each row's `[view id, acquisition id, kind id]` as its label
  (for video and still rows); the mask collator batches it with its clip, per clip length.
- **Checkpoints.** A conditioned run saves its vocabularies, `unknown_prob` and the labels table's sha256 under
  `predictor_conditioning`; a run without the option saves no such key and its predictor has no extra tensor. A
  resume and a cooldown are refused when the setting differs from the checkpoint's (on/off, vocabularies,
  `unknown_prob`). A labels table with another sha256 is refused too, unless
  `model.predictor_conditioning.accept_new_labels: true` (a rebuilt table can be legitimate, but it changes what the
  ids of some rows mean).
- **Starting from an unconditioned predictor** (`meta.init_checkpoint`) needs
  `meta.init_predictor_conditioning_fresh: true`: the rest of the predictor loads strictly and the tables start at
  zero. Without it such a checkpoint is refused.
- **Optimizer.** The tables are 2-D tensors, so they are in the weight-decayed group, as the mask tokens and the
  modality embeddings.

## Stills as 2-frame clips: what changes in the model path

- **v2:** `VideoDataset.get_item_image` reads the PNG and repeats it to its manifest's clip length (16), so a still
  is a static 16-frame clip: 8 temporal tokens of the same image, encoded by the tubelet-2 patch embedding with the
  video modality embedding.
- **v3:** the same reader with the stills manifest's own `dataset_fpcs` entry, 2: one tubelet, a 1 x 14 x 14 token
  grid. No 2-frame files are written. No frame rate, frame step or fractional option applies to a still.
- **Masks.** The collator groups samples by clip length. On one temporal token the block masks are spatial only;
  the context and target fractions match those of the 16-frame clips (the v2 masks span the whole clip in time).
  `tests/datasets/test_stills_two_frame.py` measures them.
- **Positions.** RoPE takes the temporal position 0 for every still token. `img_temporal_dim_size: 1` is unchanged:
  a 2-frame clip is not an "image" (that needs 1 frame), so stills use the video patch embedding and the video
  modality embedding, as in v2.
- **Mask tokens.** Each clip length has its own predictor mask token (upstream behaviour). The trainer now picks it
  by the clip length's position among the distinct `dataset_fpcs` (16: token 0, 2: token 1). Upstream used the
  position among the clip lengths present in the batch, which gives a batch without videos the videos' token.
  With one clip length both are 0, so earlier runs are unchanged. A run with several clip lengths saves their
  order in its checkpoints (`clip_lengths`); a resume, a cooldown or an `init_checkpoint` with another order is
  refused (the tokens would be swapped silently). Checkpoints without the key load as before.
- **Unused tokens.** The predictor still holds `len(mask) x len(dataset_fpcs)` mask tokens (22 with eleven
  manifests). Only tokens 0 and 1 are used.

## Fixes made for v3 (no change for earlier configs)

- `compute_mask_distance` (context-loss distance weights) dropped the batch axis of a clip-length group of one clip,
  which then failed in the loss. With 10% stills, a batch of 64 holds a single still in about 1% of the steps.
- The mask collator turned a mask of exactly one token into a 0-d tensor. On one temporal token a one-token context
  is possible.
- The feature monitor (and `run_monitor_offline.py`, flag `--fractional-frame-step`) now reads its clips with the
  run's `fractional_frame_step`. Before, a run with exact-rate clips was monitored with whole frame steps.

## Known limits and open points

- **12 fps changes every cached feature.** Token caches, probe caches and the RADAR token cache built at 8 fps, or
  with whole frame steps, do not match a v3 encoder. Rebuild them, and probe the encoder with `fps: 12`,
  `fractional_frame_step: true`, `temporal_padding: cycle` and `square: resize` (docs/frame_sampling.md).
- **Cycle at fractional steps.** v3 keeps v2's `cycle` padding; with fractional steps the loop is read at the
  fractional step (docs/frame_sampling.md). A short video's clip then shows a phase jump at each wrap, as in v2.
- **Weighted sampling draws with replacement** (`DistributedWeightedSampler`): within a 400-update "epoch" some clips
  are seen several times and others not at all.
- **Cooldown clip sampling.** A cooldown starting from `anneal_ckpt` is not checked for clip sampling (only a
  resume is); keep the cooldown's data section equal to its pretraining's (the tests check the shipped pairs).
  The predictor conditioning and the clip-length order are checked for both.
- **Loss weighting with `samples`** weighs clips, not tokens: a still (196 tokens) and a video clip (1,568 tokens)
  count the same. Black padding tokens are already left out of each group's mean.
- **Labels coverage.** A training row missing from the conditioning table is `unknown`. Read the per-manifest known
  counts in the log: the trainer refuses only the all-unknown cases above.
