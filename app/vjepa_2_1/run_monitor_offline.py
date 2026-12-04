# app/vjepa_2_1/run_monitor_offline.py

"""Run the pretraining feature monitor (app/vjepa_2_1/monitor.py) on saved checkpoints, one row per checkpoint.

The same `FeatureMonitor` computation as inside the trainer (teacher = `target_encoder` for the bank, student =
`encoder` for LiDAR, same clips, masks and metrics), applied after the fact to a list of checkpoints, e.g. to
calibrate the monitor on a finished run against its frozen-probe results. Drift and CKA are measured between
consecutive checkpoints of the list (in step order).

The clip preprocessing is given explicitly (`--fps`, `--frames`, `--temporal-padding`, `--square`, and
`--fractional-frame-step` for a run trained with exact-rate clips): evaluate a run with ITS training preprocessing
(the archive production runs: fps 8, 16 frames, black padding, no square). The model
is rebuilt from the run's training config (`--config`: model, patch/tubelet/crop, masks, dtype); the checkpoint
must load strictly into it (`encoder` and `target_encoder`, `module.` prefix removed; the predictor is not needed).

Each checkpoint is `PATH` or `PATH@STEP`; without `@STEP` the step is the checkpoint's `epoch` x `--ipe`. Give the
step of a cooldown checkpoint explicitly (pretraining updates + cooldown updates).

Outputs in `--out`:
  offline_monitor.csv   step, checkpoint, epoch, clips_sha256, then the monitor columns (monitor.MONITOR_COLUMNS);
                        appended after each checkpoint, so a restart skips the steps already there (same clip set)
  banks/step_<N>.pt     the clip-feature bank of each checkpoint (float16), for drift / CKA after a restart
  run.json              arguments, preprocessing, model source, clip-set checksum (appended per start)

Several GPUs: start with torchrun (`--nproc_per_node=4`); each rank encodes a shard of the clips, rank 0 measures
and writes. W&B (off by default): `--wandb-project/--wandb-entity` log every row of the CSV at the end, under
`monitor/*` against `train/global_step`, so the curves line up with a training run's.

Example (an archive production run, 4 GPUs):
    torchrun --nproc_per_node=4 -m app.vjepa_2_1.run_monitor_offline \\
        --config <production>/configs/<pretrain config>.yaml --ipe <updates per epoch> \\
        --fps 8 --frames 16 --temporal-padding black --square none \\
        --clips <monitor>/monitor_clips.csv --labels <monitor>/monitor_labels.csv \\
        --checkpoint <production>/runs/pretrain/<run>/e20.pth.tar ... \\
        --checkpoint <production>/runs/cooldown/<run>/latest.pth.tar@<pretraining + cooldown updates> \\
        --out <encoder_retrain_v2>/monitor_calibration/<run>
"""

import argparse
import copy
import csv
import json
import logging
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import yaml

from app.vjepa_2_1.monitor import (
    MONITOR_COLUMNS,
    FeatureMonitor,
    MonitorConfig,
    count_in_manifests,
    wandb_payload,
)
from src.datasets.video_dataset import TEMPORAL_PADDING_POLICIES
from src.utils.checkpoint_loader import load_weights

logger = logging.getLogger("run_monitor_offline")

RESULTS_FILE = "offline_monitor.csv"
BANKS_DIR = "banks"
RUN_FILE = "run.json"
ID_COLUMNS = ("step", "checkpoint", "epoch", "clips_sha256")
SQUARE_CHOICES = {"none": None, "pad": "pad", "resize": "resize"}


class OfflineMonitor(FeatureMonitor):
    """The trainer's monitor without its own files: the runner keeps the CSV, the banks and the previous bank."""

    def _load_state(self, start_step):
        pass

    def _save_state(self):
        pass

    def _write_csv(self, step, metrics):
        pass


# --------------------------------------------------------------------------- #
#  Checkpoints
# --------------------------------------------------------------------------- #


def parse_checkpoint(spec):
    """`PATH` or `PATH@STEP` -> (path, step or None)."""
    path, sep, step = spec.rpartition("@")
    if sep and step.isdigit() and path:
        return path, int(step)
    return spec, None


def read_checkpoint(path):
    """The checkpoint on CPU, tensors only (`load_weights`: a checkpoint is not trusted to run code)."""
    return load_weights(path, map_location="cpu")


def strip_module(state):
    return {k.removeprefix("module."): v for k, v in state.items()}


def load_encoders(checkpoint, encoder, target_encoder, path):
    """Strictly load `encoder` and `target_encoder` (or `ema_encoder`) of a training checkpoint."""
    teacher_key = "target_encoder" if "target_encoder" in checkpoint else "ema_encoder"
    for name, key, model in (("encoder", "encoder", encoder), ("target_encoder", teacher_key, target_encoder)):
        if key not in checkpoint:
            raise KeyError(f"{os.path.basename(path)} has no `{key}` (entries: {sorted(checkpoint)}).")
        try:
            model.load_state_dict(strip_module(checkpoint[key]), strict=True)
        except RuntimeError as e:
            raise RuntimeError(f"{os.path.basename(path)}: `{key}` does not match the {name} built from --config "
                               "(model_name, n_output_distillation, patch/tubelet size).") from e


def plan(specs, ipe):
    """[(step, path, epoch)] in step order. The epoch is read from each checkpoint unless every step is given."""
    items = []
    for spec in specs:
        path, step = parse_checkpoint(spec)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        epoch = None
        if step is None:
            if not ipe:
                raise ValueError(f"{os.path.basename(path)}: give `@STEP` or --ipe to derive the step from its epoch.")
            epoch = int(read_checkpoint(path)["epoch"])
            step = epoch * int(ipe)
        items.append((int(step), os.path.abspath(path), epoch))
    steps = [s for s, _, _ in items]
    if len(set(steps)) != len(steps):
        raise ValueError(f"Two checkpoints have the same step: {sorted(steps)}.")
    return sorted(items)


# --------------------------------------------------------------------------- #
#  Model
# --------------------------------------------------------------------------- #


def build_encoders(cfg, device):
    """Student and teacher as the trainer builds them (`check_checkpoint.model_kwargs`), without activation
    checkpointing (inference only; it does not change the weights)."""
    from app.vjepa_2_1.check_checkpoint import model_kwargs
    from app.vjepa_2_1.utils import init_video_model

    kwargs = model_kwargs(cfg)
    kwargs["use_activation_checkpointing"] = False
    encoder, _predictor = init_video_model(device, **kwargs)
    del _predictor
    return encoder, copy.deepcopy(encoder)


def dtype_of(cfg):
    name = str((cfg.get("meta") or {}).get("dtype", "float32")).lower()
    return {"bfloat16": (torch.bfloat16, True), "float16": (torch.float16, True)}.get(name, (torch.float32, False))


# --------------------------------------------------------------------------- #
#  Results
# --------------------------------------------------------------------------- #


def read_results(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_result(path, step, checkpoint, epoch, clips_sha256, metrics):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow([*ID_COLUMNS, *MONITOR_COLUMNS])
        writer.writerow([int(step), checkpoint, "" if epoch is None else int(epoch), clips_sha256]
                        + [f"{float(metrics.get(c, float('nan'))):.6g}" for c in MONITOR_COLUMNS])
        f.flush()
        os.fsync(f.fileno())


def bank_path(out, step):
    return os.path.join(out, BANKS_DIR, f"step_{int(step)}.pt")


def save_bank(out, step, checkpoint, clips_sha256, bank):
    path = bank_path(out, step)
    tmp = f"{path}.tmp"
    torch.save({"step": int(step), "checkpoint": checkpoint, "clips_sha256": clips_sha256,
                "bank": bank.half().cpu()}, tmp)
    os.replace(tmp, path)


def load_bank(out, step, clips_sha256):
    path = bank_path(out, step)
    if not os.path.exists(path):
        return None
    saved = load_weights(path, map_location="cpu")
    if saved.get("clips_sha256") != clips_sha256:
        return None
    return saved["bank"].float()


def log_to_wandb(args, rows, folder):
    """Log every row (step order) to a new W&B run on rank 0."""
    from src.utils.wandb_logging import PRIVATE_WANDB_SETTINGS, STEP_METRIC, finish_wandb, init_wandb, log_scalars

    from app.vjepa_2_1.monitor import define_summaries

    meta = {"wandb_project": args.wandb_project, "wandb_entity": args.wandb_entity,
            "wandb_run_name": args.wandb_run_name}
    run, _ = init_wandb(meta, {"offline_monitor": public_args(args)}, 0, folder, settings=PRIVATE_WANDB_SETTINGS)
    if run is None:
        return
    define_summaries(run, STEP_METRIC, [f"monitor/{c}" for c in MONITOR_COLUMNS])
    for row in sorted(rows, key=lambda r: int(r["step"])):
        metrics = {}
        for c in MONITOR_COLUMNS:
            try:
                metrics[c] = float(row[c])
            except (KeyError, ValueError):
                pass
        log_scalars(run, wandb_payload(metrics), step=int(row["step"]))
    finish_wandb(run)


def public_args(args):
    """The arguments with paths cut to their file names (the W&B config is not a place for private paths)."""
    out = {}
    for k, v in vars(args).items():
        if isinstance(v, str) and os.sep in v:
            v = os.path.basename(v)
        elif isinstance(v, list):
            v = [os.path.basename(parse_checkpoint(x)[0]) if isinstance(x, str) else x for x in v]
        out[k] = v
    return out


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #


def init_distributed():
    """(rank, world_size, device) from torchrun's environment; one process on its own."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return rank, world_size, device


def run(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    rank, world_size, device = init_distributed()
    out = os.path.abspath(args.out)
    if rank == 0:
        os.makedirs(os.path.join(out, BANKS_DIR), exist_ok=True)
    data, data_aug = cfg["data"], cfg.get("data_aug") or {}
    square = SQUARE_CHOICES[args.square]
    trained_with = {"fps": data.get("fps"), "frames": max(data["dataset_fpcs"]),
                    "temporal_padding": data.get("temporal_padding", "black"), "square": data_aug.get("square"),
                    "fractional_frame_step": bool(data.get("fractional_frame_step", False))}
    given = {"fps": args.fps, "frames": args.frames, "temporal_padding": args.temporal_padding, "square": square,
             "fractional_frame_step": args.fractional_frame_step}
    differ = {k: (given[k], trained_with[k]) for k in given if given[k] != trained_with[k]}
    if differ and rank == 0:
        logger.warning(f"Preprocessing differs from the training config (given, config): {differ}")

    items = plan(args.checkpoint, args.ipe)
    dtype, mixed_precision = dtype_of(cfg)
    crop_size = data.get("crop_size", 224)
    encoder, target_encoder = build_encoders(cfg, device)
    embed_dim = encoder.backbone.embed_dim
    monitor_cfg = MonitorConfig(
        clips=args.clips, labels=args.labels, every_steps=1, at_start=False, batch_size=args.batch_size,
        num_workers=args.num_workers, lidar_clips=args.lidar_clips, lidar_views=args.lidar_views,
        token_rank_clips=args.token_rank_clips, knn_k=args.knn_k, knn_temperature=args.knn_temperature,
        plateau={"enabled": False})
    monitor = OfflineMonitor(
        monitor_cfg, out, rank, world_size, device, embed_dim=embed_dim, frames=args.frames, fps=args.fps,
        crop_size=crop_size, patch_size=data["patch_size"], tubelet_size=data["tubelet_size"],
        temporal_padding=args.temporal_padding, square=square, cfgs_mask=cfg["mask"], dtype=dtype,
        mixed_precision=mixed_precision, fractional_frame_step=args.fractional_frame_step)
    sha = monitor.clips_sha256
    results_path = os.path.join(out, RESULTS_FILE)

    # Every rank decides from the file as it is before any evaluation writes to it.
    done = {int(r["step"]) for r in read_results(results_path) if r.get("clips_sha256") == sha}
    todo = [it for it in items if it[0] not in done]
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        if args.exclusion:
            from src.datasets.utils.exclusion_check import assert_no_excluded_patients

            assert_no_excluded_patients(args.clips, args.exclusion, logger=logger)
        in_train = count_in_manifests(monitor.paths, args.train_manifest) if args.train_manifest else None
        record = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv,
                  "world_size": world_size, "config": os.path.abspath(args.config), "preprocessing": given,
                  "config_preprocessing": trained_with, "clips_sha256": sha, "clips": monitor.n,
                  "monitor_clips_in_train_manifests": in_train,
                  "checkpoints": [{"step": s, "path": p} for s, p, _ in items], "already_done": sorted(done)}
        with open(os.path.join(out, RUN_FILE), "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"{len(items)} checkpoints, {len(todo)} to evaluate, {monitor.n} clips"
                    + (f" ({in_train} of them in the training manifests)" if in_train is not None else ""))

    failed = 0
    position = {s: i for i, (s, _, _) in enumerate(items)}
    for step, path, epoch in todo:
        start = time.time()
        checkpoint = read_checkpoint(path)
        if epoch is None and "epoch" in checkpoint:
            epoch = int(checkpoint["epoch"])
        load_encoders(checkpoint, encoder, target_encoder, path)
        del checkpoint
        encoder.to(device)
        target_encoder.to(device)
        if rank == 0:
            i = position[step]
            previous = load_bank(out, items[i - 1][0], sha) if i > 0 else None
            monitor.previous = None if previous is None else (items[i - 1][0], previous)
        metrics = monitor.evaluate(target_encoder, encoder, step)
        if rank == 0:
            if metrics is None:
                failed += 1
                logger.warning(f"Step {step}: monitor failed; no row written.")
            else:
                save_bank(out, step, path, sha, monitor.previous[1])
                append_result(results_path, step, path, epoch, sha, metrics)
                logger.info("step %d (%s): rankme %.1f, lidar %.1f, mean cosine %.3f, ef ridge MAE %.2f, "
                            "view kNN acc %.3f, drift %.4f, cka %.4f, %.0f s"
                            % (step, os.path.basename(path), *(metrics.get(k, math.nan) for k in (
                                "rankme", "lidar", "mean_cosine", "probe/ef_ridge_mae", "probe/view_knn_acc",
                                "drift_cosine", "cka_prev")), time.time() - start))
    if world_size > 1:
        dist.barrier()
    if rank == 0 and args.wandb_project:
        log_to_wandb(args, [r for r in read_results(results_path) if r.get("clips_sha256") == sha], out)
    if world_size > 1:
        dist.destroy_process_group()
    return failed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True, help="the run's training config (model, masks, patch/tubelet, dtype)")
    p.add_argument("--checkpoint", action="append", required=True, help="PATH or PATH@STEP; repeat")
    p.add_argument("--ipe", type=int, help="updates per epoch, for checkpoints given without @STEP")
    p.add_argument("--clips", required=True, help="monitor_clips.csv")
    p.add_argument("--labels", help="monitor_labels.csv (none: no probe)")
    # Preprocessing: required, so an old run is never measured with a new run's preprocessing by default.
    p.add_argument("--fps", type=int, required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--temporal-padding", choices=TEMPORAL_PADDING_POLICIES, required=True)
    p.add_argument("--square", choices=sorted(SQUARE_CHOICES), required=True)
    p.add_argument("--fractional-frame-step", action="store_true",
                   help="exact-rate clips (src/datasets/utils/frame_sampling.py), for a run trained with "
                        "`data.fractional_frame_step: true`")
    p.add_argument("--batch-size", type=int, default=32, help="clips per GPU")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--lidar-clips", type=int, default=1024)
    p.add_argument("--lidar-views", type=int, default=8)
    p.add_argument("--token-rank-clips", type=int, default=256)
    p.add_argument("--knn-k", type=int, default=20)
    p.add_argument("--knn-temperature", type=float, default=0.07)
    p.add_argument("--exclusion", help="check the monitor clips against this exclusion list first")
    p.add_argument("--train-manifest", action="append",
                   help="report how many monitor clips are in this training manifest (repeatable)")
    p.add_argument("--wandb-project")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-run-name")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.wandb_project and not args.wandb_entity:
        p.error("--wandb-entity is required with --wandb-project.")
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    failed = run(parse_args(argv))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
