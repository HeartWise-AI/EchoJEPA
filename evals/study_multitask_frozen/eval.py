# evals/study_multitask_frozen/eval.py

"""Frozen study-level multi-task probe, DeepCORO_CLIP style.

A study is read as a bag of its videos (`experiment.data.num_videos` slots, a random subset in
random order at every training read, reproducible seeded bags in evaluation, optionally
balanced across view families); the frozen encoder embeds every clip of every video; one probe pools the study's
tokens and reads them with one head per target (`experiment.classifier.target_label`,
`head_task`, `head_structure`, `loss_structure`, `head_weights`, `head_dropout`). Several
probes train side by side on the same features, one per `optimization.multihead_kwargs`
setting. Validation scores every study once with every probe after each epoch; `best.pt` keeps
the epoch and probe with the best selection score. `--test_only` scores the test split once with
that probe. `--val_only` rescores only validation; with `rescore: {out: <folder>, ...}` it scores validation with
the evaluation bags the `rescore` block sets (`RESCORE_KEYS`) and writes a new folder, leaving the run's files
untouched; with `rescore.manifest` it scores the studies of that external manifest instead of validation
(`external_metrics.json`). Protocol and outputs: `docs/study_multitask_probe.md`.

`pooling_mode: region` replaces the pooling by the two-pass `RegionStudyProbe` (`src/models/region_probe.py`):
the probe calls the encoder itself, once on the study's whole views and once on crops of the regions
its mask decoder finds, one study at a time. Data, heads, losses, selection and outputs are the same.
"""

import copy
import hashlib
import io
import json
import logging
import math
import os
import pprint
import random
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import default_collate

from evals.video_classification_frozen import metrics as probe_metrics
from evals.video_classification_frozen import provenance
from evals import clip_preprocessing
from evals.video_classification_frozen.eval import (
    DEFAULT_NORMALIZATION,
    CosineWDSchedule,
    WarmupCosineLRSchedule,
    gather_rng_states,
    save_atomically,
    set_rng_state,
)
from evals.video_classification_frozen.models import init_module
from evals.video_classification_frozen.utils import make_transforms
from src.datasets.utils.video import transforms as video_transforms
from src.datasets.utils.video import volume_transforms
from src.datasets.video_study_dataset import SELECTION, VideoStudyDataset, id_columns, read_split, shared_bag_options
from src.models.region_probe import RegionStudyProbe, region_options, validate_blocks
from src.models.study_probe import POOLING_MODES, StudyProbe, head_loss, head_specs, multitask_loss
from src.utils.checkpoint_loader import robust_checkpoint_loader
from src.utils.distributed import AllReduceSum, any_rank_failed, init_distributed
from src.utils.logging import AverageMeter, CSVLogger
from src.utils.wandb_logging import PRIVATE_WANDB_SETTINGS, finish_wandb, init_wandb, log_scalars, public_config

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

_GLOBAL_SEED = 0
EVAL_NAME = "study_multitask_frozen"

# How the studies of each split are read (`SELECTION`) and batched. The fingerprint holds it, so a
# probe is continued and tested only under the protocol it was trained with. Raise the version
# whenever the code changes how the probe is trained or evaluated in a way these fields do not describe.
# Version 3 joins two version-2 changes made in parallel: seeded evaluation bags (`sampling_mode`, `eval_seed`)
# and identifier columns read as text. Probes of either version 2 are not resumed or tested under it.
PROTOCOL = {
    "version": 3,
    "train": {"videos": "random when `shuffle_videos`, else fixed", "clip_positions": "random", "drop_last": True},
    "evaluation": {"videos": "seeded bags using sampling_mode", "clip_positions": "fixed", "drop_last": False},
    "identifiers": "video, study, view and patient columns read as text; studies in text order",
}
# What a `rescore` may set for the validation bags (`experiment.data.*` and `experiment.evaluation.num_bags` of
# the run stay as trained): how the evaluation bags are drawn, nothing the probe learned from.
RESCORE_KEYS = ("sampling_mode", "eval_seed", "view_family_map", "filler_families", "num_bags")
# Metrics a selection rule `<head>/<metric>` may name, per head task (as `head_metrics` reports
# them), and the direction that is better.
TASK_METRICS = {
    "regression": {"loss", "mae", "rmse", "r2", "pearson_r"},
    "binary": {"loss", "auroc", "auprc", "acc"},
    "classification": {"loss", "acc", "auroc"},
}
LOWER_IS_BETTER = {"loss", "mae", "rmse"}
# The pooling mode of the two-pass region probe, next to `POOLING_MODES` of `StudyProbe`.
REGION_MODE = "region"


def main(args_eval, resume_preempt=False):
    test_only = bool(args_eval.get("test_only", False))
    val_only = bool(args_eval.get("val_only", False))
    if test_only and val_only:
        raise ValueError("Choose either val_only or test_only.")
    scoring_only = test_only or val_only
    # Rescore: the selected probe of a finished run, scored on validation with other evaluation bags, written
    # to its own folder (the run's val_metrics.json, predictions and wandb run are left as they are).
    rescore = args_eval.get("rescore")
    rescore_out, rescore_bags, external_path = None, {}, None
    if rescore is not None:
        if not val_only:
            raise ValueError("`rescore` needs --val_only: it scores validation only, never the test split.")
        if not isinstance(rescore, dict):
            raise ValueError("`rescore` is a mapping: `out`, optionally `manifest`, and any of "
                             + ", ".join(RESCORE_KEYS) + ".")
        unknown = sorted(set(rescore) - {"out", "manifest", *RESCORE_KEYS})
        if unknown:
            raise ValueError(f"`rescore` sets only `out`, `manifest` and the evaluation bags "
                             f"({', '.join(RESCORE_KEYS)}), not {unknown}.")
        rescore_out = rescore.get("out")
        rescore_bags = {k: rescore[k] for k in RESCORE_KEYS if k in rescore}
        if not rescore_out or not os.path.isabs(rescore_out):
            raise ValueError("`rescore.out` must be an absolute folder for the rescored outputs.")
        if os.path.lexists(rescore_out):
            raise FileExistsError(f"`rescore.out` {rescore_out} already exists: a rescore writes a new folder.")
        # External validation: `rescore.manifest` names a manifest of studies from elsewhere (no split column: every
        # row is scored), read with the run's columns and scored in place of validation, with the validation bags.
        external_path = rescore.get("manifest")
        if external_path is not None and (not isinstance(external_path, str) or not os.path.isabs(external_path)):
            raise ValueError("`rescore.manifest` must be an absolute path to the external manifest.")
    pretrain_folder = args_eval.get("folder")
    tag = args_eval.get("tag")
    num_workers = int(args_eval.get("num_workers", 8))
    resume_checkpoint = bool(args_eval.get("resume_checkpoint", False) or resume_preempt)
    seed = int((args_eval.get("meta") or {}).get("seed", _GLOBAL_SEED))

    # -- ENCODER
    args_pretrain = args_eval["model_kwargs"]
    checkpoint = args_pretrain["checkpoint"]
    encoder_settings = copy.deepcopy({"module_name": args_pretrain.get("module_name"),
                                      "pretrain_kwargs": args_pretrain.get("pretrain_kwargs"),
                                      "wrapper_kwargs": args_pretrain.get("wrapper_kwargs")})

    args_exp = args_eval["experiment"]
    # -- DATA (DeepCORO_CLIP's dataset keys)
    args_data = args_exp["data"]
    split_column = args_data.get("split_column", "split") if args_data.get("data_filename") else None
    path_column = args_data.get("datapoint_loc_label", "video_path")
    group_column = args_data.get("groupby_column", "study_id")
    view_column = args_data.get("view_column")
    views = args_data.get("views")
    num_videos = int(args_data.get("num_videos", 8))
    shuffle_videos = bool(args_data.get("shuffle_videos", True))
    num_clips_per_video = int(args_data.get("num_clips_per_video", 1))
    frames_per_clip = int(args_data.get("frames_per_clip", 16))
    frame_step = args_data.get("frame_step", 2)
    duration = args_data.get("clip_duration")
    fps = args_data.get("fps")
    if duration is not None or fps is not None:
        frame_step = None
    resolution = int(args_data.get("resolution", 224))
    normalization = args_data.get("normalization")
    min_videos = int(args_data.get("min_videos", 1))
    view_labels_map = args_data.get("view_labels_map")
    # Clip preprocessing as the encoder was pretrained (`evals/clip_preprocessing.py`): `temporal_padding` (black,
    # loop or cycle) and `square` (null, pad or resize) in `experiment.data`; absent keys keep black and no square. A scoring
    # run (test, validation, rescore, external manifest) must give the values the probe was trained with.
    preprocessing = clip_preprocessing.read(args_data)

    # -- PROBE (DeepCORO_CLIP's head keys)
    args_classifier = args_exp["classifier"]
    specs = head_specs(args_classifier)
    pooling_mode = args_classifier.get("pooling_mode", "attentive")
    if pooling_mode not in (*POOLING_MODES, REGION_MODE):
        raise ValueError(f"`experiment.classifier.pooling_mode` is one of {(*POOLING_MODES, REGION_MODE)}, "
                         f"not {pooling_mode!r}.")
    region = pooling_mode == REGION_MODE
    if not region and args_classifier.get("region") is not None:
        raise ValueError("`experiment.classifier.region` is read only with `pooling_mode: region`.")
    num_heads = int(args_classifier.get("num_heads", 16))
    # The pooling layers' learning rate as a multiple of the heads' (null: the same), as DeepCORO_CLIP's attention_lr.
    pooler_lr_scale = args_classifier.get("pooler_lr_scale")
    if pooler_lr_scale is not None and not float(pooler_lr_scale) > 0:
        raise ValueError("`experiment.classifier.pooler_lr_scale` must be positive.")
    if pooler_lr_scale is not None and region:
        raise ValueError("`pooler_lr_scale` is for the study probe; region pooling holds the encoder in its probe.")
    num_probe_blocks = int(args_classifier.get("num_probe_blocks", 4))
    attention_hidden = int(args_classifier.get("attention_hidden", 256))
    probe_dropout = float(args_classifier.get("dropout", 0.0))
    labels_map = args_classifier.get("labels_map")
    use_view_embedding = bool(args_classifier.get("use_view_embedding", False))
    if use_view_embedding and not (view_labels_map and view_column):
        raise ValueError("`use_view_embedding` needs `experiment.data.view_column` and `view_labels_map`.")
    num_view_classes = len(set(int(v) for v in view_labels_map.values())) if use_view_embedding else 0
    if args_data.get("view_probability_columns") and not use_view_embedding:
        raise ValueError("view_probability_columns requires use_view_embedding.")
    probe_options = (region_options(args_classifier, args_data, args_pretrain, specs) if region
                     else study_probe_options(args_classifier, args_data, args_pretrain))
    data_options = {k: args_data[k] for k in (
        # filler_families: only when set, so the fingerprints of configs without it stay as they were.
        "sampling_mode", "eval_seed", "view_family_map", "filler_families", "view_probability_columns",
        "acquisition_column", "acquisition_labels_map", "patient_column") if k in args_data}
    data_options.setdefault("eval_seed", 0)  # identical evaluation bags across training seeds
    # Exact-rate clips (src/datasets/utils/frame_sampling.py): passed and recorded only when on, so the fingerprints
    # of runs made without it stay as they were.
    if args_data.get("fractional_frame_step"):
        data_options["fractional_frame_step"] = True
    bag_options = shared_bag_options(args_data, seed)

    # -- ENCODER FINE-TUNING: the top `trainable_blocks` transformer blocks (and the final norm)
    # train with their own learning rate; 0 keeps the encoder frozen.
    args_encoder = args_exp.get("encoder") or {}
    trainable_blocks = int(args_encoder.get("trainable_blocks", 0))
    if trainable_blocks < 0:
        raise ValueError("`experiment.encoder.trainable_blocks` must not be negative.")
    # Layer-wise learning-rate decay over the trainable blocks (null: one learning rate), as in BEiT/DeepCORO.
    layer_decay = args_encoder.get("layer_decay")
    if layer_decay is not None and not 0 < float(layer_decay) <= 1:
        raise ValueError("`experiment.encoder.layer_decay` must be in (0, 1].")
    encoder_opt_kwargs = None
    if trainable_blocks:
        encoder_opt_kwargs = dict(
            ref_wd=float(args_encoder.get("weight_decay", 0.0)),
            final_wd=float(args_encoder.get("final_weight_decay", args_encoder.get("weight_decay", 0.0))),
            start_lr=float(args_encoder.get("start_lr", args_encoder["lr"])), ref_lr=float(args_encoder["lr"]),
            final_lr=float(args_encoder.get("final_lr", 0.0)), warmup=float(args_encoder.get("warmup", 0.0)))

    # -- EVALUATION
    args_evaluation = args_exp.get("evaluation") or {}
    selection = args_evaluation.get("selection", "weighted_loss")
    selection_rule = parse_selection(selection, specs)
    num_eval_bags = int(args_evaluation.get("num_bags", 1))
    if num_eval_bags < 1:
        raise ValueError("evaluation.num_bags must be positive.")
    eval_mode = args_data.get("sampling_mode") or ("random" if shuffle_videos else "fixed")
    if num_eval_bags > 1 and eval_mode == "fixed":
        raise ValueError("evaluation.num_bags > 1 needs random or view_balanced sampling: fixed bags are identical.")
    # The validation bags: the run's, or a rescore's. Training keeps the run's settings either way.
    run_bags = {"sampling_mode": eval_mode, "eval_seed": int(args_data.get("eval_seed", 0)),
                "view_family_map": args_data.get("view_family_map"),
                "filler_families": args_data.get("filler_families"), "num_bags": num_eval_bags}
    val_bags = {**run_bags, **rescore_bags}
    val_bags["num_bags"] = int(val_bags["num_bags"])
    if val_bags["num_bags"] < 1:
        raise ValueError("rescore.num_bags must be positive.")
    if val_bags["num_bags"] > 1 and val_bags["sampling_mode"] == "fixed":
        raise ValueError("rescore.num_bags > 1 needs random or view_balanced sampling: fixed bags are identical.")

    # -- OPTIMIZATION
    args_opt = args_exp["optimization"]
    batch_size = int(args_opt["batch_size"])
    num_epochs = int(args_opt["num_epochs"])
    use_bfloat16 = bool(args_opt.get("use_bfloat16", True))
    opt_kwargs = [
        dict(ref_wd=k.get("weight_decay"), final_wd=k.get("final_weight_decay"), start_lr=k.get("start_lr"),
             ref_lr=k.get("lr"), final_lr=k.get("final_lr"), warmup=k.get("warmup", 0.0))
        for k in args_opt["multihead_kwargs"]
    ]
    probe_names = [f"probe{i}_lr{k['ref_lr']:g}_wd{k['ref_wd']:g}" for i, k in enumerate(opt_kwargs)]
    if trainable_blocks and len(opt_kwargs) != 1:
        raise ValueError("With `experiment.encoder.trainable_blocks` > 0 the probes would share the encoder's "
                         "gradients: give `multihead_kwargs` one setting.")
    if region and len(opt_kwargs) != 1:
        raise ValueError("Region pooling runs the encoder inside the probe: give `multihead_kwargs` one setting.")
    # The largest gradient norm of a step, over the probe and the encoder's trainable blocks together
    # (null: no clipping), as `optimization.clip_grad` of the V-JEPA 2.1 trainer.
    clip_grad = args_opt.get("clip_grad")
    if clip_grad is not None:
        if isinstance(clip_grad, (bool, str)) or not float(clip_grad) > 0:
            raise ValueError(f"optimization.clip_grad must be a positive number or null, got {clip_grad!r}.")
        if len(opt_kwargs) != 1:
            raise ValueError("`optimization.clip_grad` clips one probe's step: give `multihead_kwargs` one setting.")
        clip_grad = float(clip_grad)

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    world_size, rank = init_distributed()
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    use_ddp = dist.is_available() and dist.is_initialized() and world_size > 1
    if region and world_size > 1:
        raise ValueError("Region pooling trains one study at a time on one GPU: run it with one task.")

    folder = os.path.join(pretrain_folder, EVAL_NAME)
    if tag:
        folder = os.path.join(folder, tag)
    if rescore_out is not None:
        run_folder, out = os.path.realpath(folder), os.path.realpath(rescore_out)
        if os.path.commonpath([run_folder, out]) == run_folder:
            raise ValueError("`rescore.out` must be outside the run folder, so the run's own files stay as they are.")
        if not os.path.isfile(os.path.join(folder, "best.pt")):
            raise FileNotFoundError(f"No finished probe to rescore in {folder}.")
    os.makedirs(folder, exist_ok=True)
    latest_path = os.path.join(folder, "latest.pt")
    best_path = os.path.join(folder, "best.pt")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -- DATA
    transform_kwargs = dict(random_horizontal_flip=False, motion_shift=False, crop_size=resolution,
                            num_views_per_clip=1, normalize=normalization or DEFAULT_NORMALIZATION,
                            **augmentation_options(args_data.get("augmentation")))

    def make_dataset(split, training, table=None):
        options, shuffle = data_options, shuffle_videos
        # The rescore's bags apply to the studies it scores: validation, or the external studies in its place (then
        # validation, only checked for overlap, keeps the run's bags, e.g. its filler families).
        if rescore_out is not None and not training and (external_path is None or split == "external"):
            # A rescore's validation bags. `shuffle_videos` only shapes training reads; it is set from the
            # evaluation mode so that a run trained with it off can be rescored with random or view-balanced bags.
            options = {**data_options, "sampling_mode": val_bags["sampling_mode"], "eval_seed": val_bags["eval_seed"]}
            # A key the rescore sets to null is dropped, e.g. `filler_families: null` to score a probe trained
            # with filler families on random bags (the dataset refuses them outside view_balanced).
            for key in ("view_family_map", "filler_families"):
                options.pop(key, None)
                if val_bags[key] is not None:
                    options[key] = val_bags[key]
            shuffle = val_bags["sampling_mode"] != "fixed"
        return VideoStudyDataset(
            read_split(args_data, split) if table is None else table, path_column=path_column,
            group_column=group_column,
            target_columns=list(specs), view_column=view_column, views=views, labels_map=labels_map,
            num_videos=num_videos, shuffle_videos=shuffle, training=training,
            frames_per_clip=frames_per_clip, frame_step=frame_step, duration=duration, fps=fps,
            num_clips_per_video=num_clips_per_video, temporal_padding=preprocessing["temporal_padding"],
            transform=(WholeFrames(probe_options["source_resolution"], square=preprocessing["square"]) if region
                       else make_transforms(training=training, square=preprocessing["square"], **transform_kwargs)),
            min_videos=min_videos, view_labels_map=view_labels_map, **options, **bag_options,
        )

    train_dataset = make_dataset("train", training=True)
    val_dataset = make_dataset("val", training=False)
    check_disjoint({"train": train_dataset, "val": val_dataset})
    normalization_targets = target_normalization(specs, train_dataset.targets, args_classifier)
    resolve_class_weights(specs, train_dataset.targets, args_classifier)
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=PROTOCOL["train"]["drop_last"])
    train_loader = torch.utils.data.DataLoader(
        train_dataset, sampler=train_sampler, batch_size=batch_size, drop_last=PROTOCOL["train"]["drop_last"],
        num_workers=num_workers, pin_memory=True, persistent_workers=False)
    ipe = len(train_loader)
    logger.info(f"Dataloader created... iterations per epoch: {ipe}")
    if ipe == 0 and not scoring_only:
        raise ValueError(f"The training split gives no full batch of {batch_size} studies on each of {world_size} "
                         "GPUs: nothing to train on.")

    # -- MODELS
    encoder = init_module(module_name=args_pretrain["module_name"], frames_per_clip=frames_per_clip,
                          resolution=resolution, checkpoint=checkpoint, model_kwargs=args_pretrain["pretrain_kwargs"],
                          wrapper_kwargs=args_pretrain.get("wrapper_kwargs"), device=device)
    if region:
        blocks = getattr(getattr(encoder, "model", encoder), "blocks", None)
        if blocks is None:
            raise ValueError("Region pooling reads the encoder's `blocks`, which this encoder does not have.")
        validate_blocks(probe_options["decoder"]["blocks"], len(blocks))
        probes = [RegionStudyProbe(embed_dim=encoder.embed_dim, heads=specs, attention_hidden=attention_hidden,
                                   dropout=probe_dropout, normalization=normalization_targets,
                                   pixel_normalization=normalization or DEFAULT_NORMALIZATION, **probe_options)]
        # The files' hashes join the fingerprint: a probe is continued only on the weights it started from.
        probe_settings = {"region": {**probe_options, **load_region_weights(probes[0], args_classifier["region"])}}
        probes[0].to(device)
    else:
        check_token_grid(encoder, probe_options["token_grid"], frames_per_clip, resolution, device)
        probes = [
            StudyProbe(embed_dim=encoder.embed_dim, heads=specs, pooling_mode=pooling_mode, num_heads=num_heads,
                       depth=num_probe_blocks, attention_hidden=attention_hidden, dropout=probe_dropout,
                       num_view_classes=num_view_classes, **probe_options).to(device)
            for _ in opt_kwargs
        ]
        probe_settings = probe_options
    logger.info(f"Initialized {len(probes)} study probes ({pooling_mode}) with heads {list(specs)}"
                f"{f' and {num_view_classes} view classes' if num_view_classes else ''}")
    if use_ddp:
        probes = [DistributedDataParallel(p, static_graph=True) for p in probes]
    optimizers, schedulers, wd_schedulers = init_opt(probes, opt_kwargs, ipe, num_epochs,
                                                     lr_groups=lambda p: probe_lr_groups(p, pooler_lr_scale))

    trainable = unfreeze_top_blocks(encoder, trainable_blocks)
    encoder_module = encoder
    if trainable:
        if use_ddp:
            encoder = DistributedDataParallel(encoder, static_graph=True)
        enc_opt, enc_sched, enc_wd = init_opt(
            [encoder], [encoder_opt_kwargs], ipe, num_epochs,
            lr_groups=lambda e: encoder_lr_groups(e, trainable_blocks, layer_decay))
        optimizers += enc_opt
        schedulers += enc_sched
        wd_schedulers += enc_wd
        logger.info(f"Training the top {trainable_blocks} encoder blocks ({sum(p.numel() for p in trainable)} "
                    f"parameters) at lr {encoder_opt_kwargs['ref_lr']:g}")
    else:
        if any(p.requires_grad for p in encoder.parameters()):
            raise RuntimeError("The encoder must be frozen: some of its parameters require gradients.")
        frozen = {id(p) for p in encoder.parameters()}
        if any(id(p) in frozen for o in optimizers for g in o.param_groups for p in g["params"]):
            raise RuntimeError("An optimizer holds encoder parameters: only the probe may be trained.")
    per_probe = sum(p.numel() for p in probes[0].parameters() if p.requires_grad)
    parameter_counts = {"encoder_total": sum(p.numel() for p in encoder_module.parameters()),
                        "encoder_trainable": sum(p.numel() for p in trainable), "encoder_trainable_blocks": trainable_blocks,
                        "probes": len(probes), "probe_trainable_each": per_probe,
                        "probe_trainable_total": per_probe * len(probes)}

    # -- FINGERPRINT: a probe is resumed and tested only with the encoder, data and settings it was trained with.
    settings = {
        "encoder": encoder_settings,
        "classifier": {"pooling_mode": pooling_mode, "num_heads": num_heads, "num_probe_blocks": num_probe_blocks,
                       "attention_hidden": attention_hidden, "dropout": probe_dropout, "heads": specs,
                       "labels_map": labels_map, "use_view_embedding": use_view_embedding, **probe_settings},
        "encoder_training": {"trainable_blocks": trainable_blocks, "optimization": encoder_opt_kwargs,
                             **({"layer_decay": float(layer_decay)} if layer_decay is not None else {})},
        "data": {"split_column": split_column, "path_column": path_column, "group_column": group_column,
                 "view_column": view_column, "views": list(views) if views else None,
                 "view_labels_map": view_labels_map,
                 "num_videos": num_videos, "shuffle_videos": shuffle_videos,
                 "num_clips_per_video": num_clips_per_video, "frames_per_clip": frames_per_clip,
                 "frame_step": frame_step, "clip_duration": duration, "fps": fps, "resolution": resolution,
                 "normalization": normalization, "min_videos": min_videos, **data_options,
                 # only when not the default, so the fingerprints of earlier probes stay as they were.
                 **clip_preprocessing.non_default(preprocessing),
                 # only when set, so the fingerprints of configs without it stay as they were.
                 **({"augmentation": augmentation_options(args_data["augmentation"])}
                    if args_data.get("augmentation") is not None else {})},
        "evaluation": {"num_bags": num_eval_bags},
        "optimization": {"batch_size": batch_size, "num_epochs": num_epochs, "use_bfloat16": use_bfloat16,
                         "multihead_kwargs": args_opt["multihead_kwargs"],
                         **({} if clip_grad is None else {"clip_grad": clip_grad}),
                         **({"pooler_lr_scale": float(pooler_lr_scale)} if pooler_lr_scale is not None else {})},
        "selection": selection,
        "protocol": copy.deepcopy(PROTOCOL),
        "seed": seed,
        "world_size": world_size,
    }
    if bag_options:
        settings["bags"] = {"train": train_dataset.bag_record(), "val": val_dataset.bag_record()}
    manifests = manifest_paths(args_data)
    fingerprint = shared(rank, world_size, device, lambda: provenance.fingerprint(
        checkpoint, manifests, {h: dict(v) for h, v in normalization_targets.items()}, settings))

    # -- RESUME
    start_epoch, history = 0, {}
    if resume_checkpoint and os.path.exists(latest_path) and not scoring_only:
        start_epoch, history = load_checkpoint(latest_path, probes, optimizers, encoder_module if trainable else None)
        provenance.check_fingerprint(history.get("fingerprint"), fingerprint, f"The probe in {folder}")
        for _ in range(start_epoch * ipe):
            [s.step() for s in schedulers]
            [w.step() for w in wd_schedulers]

    run_info = None
    if rank == 0:
        run_info = describe_run(args_eval, checkpoint, manifests, fingerprint, seed, parameter_counts, opt_kwargs,
                                batch_size, world_size, num_epochs, specs, normalization_targets, selection,
                                {"train": train_dataset, "val": val_dataset})
        if not scoring_only:
            save_run_record(folder, args_eval, run_info, fresh=start_epoch == 0)

    wandb_run, wandb_error = None, None
    if rescore_out is None:  # a rescore must not log into the run's wandb run
        try:
            wandb_run, _ = init_wandb(args_eval.get("meta") or {}, {**public_config(args_eval), "run_info": run_info},
                                      rank, folder, resuming_training=start_epoch > 0 or scoring_only,
                                      settings=PRIVATE_WANDB_SETTINGS)
        except Exception as e:
            wandb_error = e
    if any_rank_failed(wandb_error is not None, device=device):
        if wandb_error is not None:
            raise wandb_error
        raise RuntimeError("wandb initialization failed on another rank: aborting.")

    score_kwargs = dict(device=device, encoder=encoder_module, batch_size=batch_size, num_workers=num_workers,
                        use_bfloat16=use_bfloat16, specs=specs, normalization=normalization_targets, rank=rank,
                        world_size=world_size, num_bags=val_bags["num_bags"])

    if scoring_only:
        test_dataset = make_dataset("test", training=False) if test_only else None
        external = None
        if external_path is not None:
            # The external studies must share no study or patient with the splits the probe was trained and
            # selected on (identifiers compared as text; give an external set its own identifier prefix).
            # One snapshot per rank, read once, hashed and parsed from the same bytes; all ranks must hold the same
            # one, or a manifest changed while they read it would score mixed revisions.
            with open(external_path, "rb") as f:
                raw = f.read()
            digest = hashlib.sha256(raw).hexdigest()
            if dist.is_available() and dist.is_initialized() and world_size > 1:
                digests = [None] * world_size
                dist.all_gather_object(digests, digest)
                if len(set(digests)) != 1:
                    raise RuntimeError(f"{external_path} changed while the ranks read it: score it again.")
            table = pd.read_csv(io.BytesIO(raw), dtype=id_columns(args_data))
            external_dataset = make_dataset("external", training=False, table=table)
            check_disjoint({"train": train_dataset, "val": val_dataset, "external": external_dataset})
            # The run's `views` and `min_videos` apply: studies they leave out are counted, not scored.
            manifest_studies = int(table[group_column].nunique())
            if len(external_dataset) < manifest_studies:
                logger.warning(f"{manifest_studies - len(external_dataset)} of {manifest_studies} external studies "
                               "left out by the run's views/min_videos.")
            external = {"dataset": external_dataset,
                        "manifest": {"file": os.path.basename(external_path), "rows": int(len(table)),
                                     "sha256": digest, "manifest_studies": manifest_studies,
                                     "studies": len(external_dataset)}}
        if test_only:
            check_disjoint({"train": train_dataset, "val": val_dataset, "test": test_dataset})
            # The fingerprint leaves out a separate test manifest; record the one scored here.
            test_path = args_data.get("dataset_test")
            if run_info is not None and test_path and not args_data.get("data_filename"):
                with open(test_path) as f:
                    rows = sum(1 for line in f if line.strip())
                run_info["manifests"]["dataset_test"] = {"file": os.path.basename(test_path),
                                                         "sha256": provenance.sha256(test_path), "rows": rows}
        run_test(folder=folder, probes=probes, probe_names=probe_names, val_dataset=val_dataset, trainable=bool(trainable),
                 test_dataset=test_dataset, num_epochs=num_epochs, fingerprint=fingerprint,
                 selection_rule=selection_rule, run_info=run_info, wandb_run=wandb_run, step=num_epochs * ipe,
                 val_only=val_only, rescore_out=rescore_out,
                 rescore_bags=None if rescore_out is None else {"run": run_bags, "rescore": val_bags},
                 external=external, bootstrap=int(args_evaluation.get("bootstrap", 1000)), **score_kwargs)
        finish_wandb(wandb_run)
        return

    csv_logger = None
    if rank == 0:
        csv_logger = CSVLogger(os.path.join(folder, f"log_r{rank}.csv"), ("%d", "epoch"), ("%.5f", "train_loss"),
                               ("%.5f", "val_score"), ("%d", "val_probe"))
    best_score = float(history.get("best_score", np.inf))
    best_epoch = history.get("best_epoch")
    best_probe = history.get("best_probe")
    if start_epoch > 0 and history.get("rng_states"):
        set_rng_state(history["rng_states"][rank])

    for epoch in range(start_epoch, num_epochs):
        logger.info(f"Epoch {epoch + 1}")
        train_sampler.set_epoch(epoch)
        train_dataset.set_epoch(epoch)
        train_losses, train_head_losses = train_one_epoch(
            device=device, encoder=encoder, probes=probes, optimizers=optimizers, schedulers=schedulers,
            wd_schedulers=wd_schedulers, loader=train_loader, use_bfloat16=use_bfloat16, specs=specs,
            normalization=normalization_targets, encoder_trainable=bool(trainable), world_size=world_size,
            clip_grad=clip_grad)
        val = [evaluate(prediction, specs, normalization_targets, selection_rule)
               for prediction in score_studies(dataset=val_dataset, probes=probes, **score_kwargs)]
        scores = np.asarray([v["score"] for v in val], dtype=float)
        if not np.isfinite(scores).any():
            raise RuntimeError(f"No probe has a finite validation {selection} at epoch {epoch + 1}: the selection "
                               "metric is undefined on this validation split (e.g. one class only, or no target), "
                               "or every probe has a non-finite output.")
        probe = int(np.argmin(np.where(np.isfinite(scores), scores, np.inf)))
        score = float(scores[probe])
        is_best = score < best_score
        if is_best:
            best_score, best_epoch, best_probe = score, epoch + 1, probe
        logger.info(f"[{epoch + 1:5d}] train loss {train_losses.min():.4f}  val {selection} {score:.4f} "
                    f"({probe_names[probe]})  best {best_score:.4f} at epoch {best_epoch}")
        if csv_logger is not None:
            csv_logger.log(epoch + 1, float(train_losses.min()), score, probe)

        payload = {"probe/epoch": epoch + 1, "probe/train_loss": float(train_losses.min()),
                   "probe/val_score": score, "probe/val_score_best": best_score, "probe/best_epoch": best_epoch,
                   **{f"probe/lr/{n}": float(o.param_groups[0]["lr"]) for n, o in zip(probe_names, optimizers)},
                   **{f"probe/train_loss/{n}": float(v) for n, v in zip(probe_names, train_losses)},
                   **{f"probe/val_score/{n}": float(v["score"]) for n, v in zip(probe_names, val)},
                   "probe/val_failed_studies": val[0]["failed"]}
        for head, metrics in val[probe]["heads"].items():
            payload.update({f"probe/val/{head}/{k}": float(v) for k, v in metrics.items()})
            payload[f"probe/train_loss/{head}"] = float(train_head_losses[probe][head])
        log_scalars(wandb_run, payload, step=(epoch + 1) * ipe)

        save_checkpoint(folder, probes, optimizers, epoch + 1, val, scores, best_score, best_epoch, best_probe,
                        normalization_targets, specs, fingerprint, opt_kwargs, selection, world_size, is_best, rank,
                        device, encoder=encoder_module if trainable else None)
    # Record the selected epoch explicitly; W&B's last-epoch summaries are not the selected result.
    run_test(folder=folder, probes=probes, probe_names=probe_names, val_dataset=val_dataset,
             test_dataset=None, num_epochs=num_epochs, fingerprint=fingerprint, selection_rule=selection_rule,
             run_info=run_info, wandb_run=wandb_run, step=num_epochs * ipe, trainable=bool(trainable),
             val_only=True, **score_kwargs)
    finish_wandb(wandb_run)


def unfreeze_top_blocks(encoder, trainable_blocks):
    """Let the encoder's top `trainable_blocks` transformer blocks and its output norm train
    (`norm`, or V-JEPA 2.1's `norms_block[-1]`, the one its forward applies to the last layer);
    everything else stays frozen. Returns the trainable parameters (none when 0)."""
    for p in encoder.parameters():
        p.requires_grad = False
    if not trainable_blocks:
        return []
    vit = getattr(encoder, "model", encoder)
    blocks = getattr(vit, "blocks", None)
    if blocks is None:
        raise ValueError("The encoder has no `blocks` to unfreeze.")
    if trainable_blocks > len(blocks):
        raise ValueError(f"`trainable_blocks` is {trainable_blocks}, but the encoder has {len(blocks)} blocks.")
    modules = list(blocks[len(blocks) - trainable_blocks:])
    norm = getattr(vit, "norm", None)
    if norm is None and getattr(vit, "norms_block", None) is not None:
        norm = vit.norms_block[-1]
    if norm is not None:
        modules.append(norm)
    trainable = [p for m in modules for p in m.parameters()]
    for p in trainable:
        p.requires_grad = True
    return trainable


# --------------------------------------------------------------------------------------------- #
# Configuration helpers
# --------------------------------------------------------------------------------------------- #

def manifest_paths(args_data):
    """{name: path} of the manifests the config names (unused ones `None`), for the fingerprint."""
    if args_data.get("data_filename"):
        return {"data_filename": args_data["data_filename"]}
    # Training and validation-only runs must not open a separate test manifest, even to hash it.
    return {split: args_data.get(f"dataset_{split}") for split in ("train", "val")}


def study_probe_options(classifier, data, pretrained):
    """Resolve architecture options once for construction and checkpoint fingerprinting."""
    encoder = pretrained.get("pretrain_kwargs", {}).get("encoder", {})
    study_use_rope = bool(classifier.get("study_use_rope", False))
    grid = None
    if classifier.get("pooling_mode") == "hierarchical" or study_use_rope:
        patch = int(encoder.get("patch_size", 16))
        tubelet = int(encoder.get("tubelet_size", 2))
        frames, resolution = int(data.get("frames_per_clip", 16)), int(data.get("resolution", 224))
        if frames % tubelet or resolution % patch:
            raise ValueError("Hierarchical pooling and study RoPE require frames/resolution divisible by "
                             "tubelet/patch size.")
        grid = (frames // tubelet, resolution // patch, resolution // patch)
    options = dict(query_mode=classifier.get("query_mode", "shared"), task_groups=classifier.get("task_groups"),
                   view_dropout=float(classifier.get("view_dropout", 0.0)),
                   num_acquisition_classes=len(set((data.get("acquisition_labels_map") or {}).values())),
                   local_depth=int(classifier.get("local_depth", 1)),
                   local_num_queries=int(classifier.get("local_num_queries", 4)),
                   local_use_rope=bool(classifier.get("local_use_rope", False)), token_grid=grid,
                   num_clips_per_video=int(data.get("num_clips_per_video", 1)))
    if study_use_rope:  # only when on, so the fingerprints of configs without it stay as they were
        options["study_use_rope"] = True
    if classifier.get("hybrid_attention"):  # likewise
        options["hybrid_attention"] = True
    return options


class WholeFrames:
    """The clip transform of region pooling: every frame resized (not cropped) to `size` x `size`,
    values in [0, 1], no augmentation and no normalization (`RegionStudyProbe` normalizes what it
    gives the encoder, since it cuts its crops from these frames). Returns one view, as the
    probe transforms do."""

    def __init__(self, size, square=None):
        self.square = video_transforms.resolve_square_mode(square)
        self.transform = video_transforms.Compose([
            video_transforms.Resize((size, size), interpolation="bilinear"), volume_transforms.ClipToTensor()])

    def __call__(self, clip):
        # `square` (off by default) squares the frame first, as the encoder's pretraining did.
        return [self.transform(video_transforms.square_frames(clip, self.square))]


def load_region_weights(probe, region):
    """Load the weights `experiment.classifier.region` names into a `RegionStudyProbe`: the region
    decoder (the `region_decoder` entry of `decoder.checkpoint`) and, with `init_checkpoint`, the
    rest of the probe (its `probe` entry), both strictly and with `weights_only=True` (a `probe`
    entry may lack the study pooler, see `RegionStudyProbe.load_weights`). Returns the files'
    SHA-256 for the fingerprint."""
    paths = {"decoder_sha256": region["decoder"]["checkpoint"], "init_sha256": region.get("init_checkpoint")}
    states = {}
    for (name, path), entry in zip(paths.items(), ("region_decoder", "probe")):
        if path is None:
            continue
        saved = load_probe_checkpoint(path)
        if not isinstance(saved, dict) or entry not in saved:
            raise KeyError(f"{path} has no `{entry}` entry: a region probe's weights file holds `region_decoder` "
                           "and, for `init_checkpoint`, `probe` (docs/study_multitask_probe.md).")
        states[entry] = saved[entry]
    if probe.load_weights(states["region_decoder"], states.get("probe")):
        logger.info(f"{paths['init_sha256']} has no study pooler: the probe's pooler starts from its initial values.")
    return {name: None if path is None else provenance.sha256(path) for name, path in paths.items()}


def check_token_grid(encoder, grid, frames_per_clip, resolution, device):
    """Refuse a token grid (hierarchical pooling, study RoPE) that does not match the loaded
    encoder: one blank clip must come out as exactly `T x H x W` tokens of the grid."""
    if grid is None:
        return
    clip = torch.zeros(1, 3, frames_per_clip, resolution, resolution, device=device)
    with torch.no_grad():
        tokens = encoder([[clip]], [torch.arange(frames_per_clip, device=device)[None]])[0].shape[1]
    if tokens != math.prod(grid):
        raise ValueError(f"The probe assumes a {'x'.join(map(str, grid))} token grid per clip "
                         f"({math.prod(grid)} tokens), but the loaded encoder gives {tokens}: set patch_size and "
                         "tubelet_size in pretrain_kwargs.encoder to the encoder's.")


def parse_selection(selection, specs):
    """The selection rule: `weighted_loss` (the training objective on validation, lower is better)
    or `<head>/<metric>`, a metric `head_metrics` reports for that head's task (e.g. `lvef/mae`,
    `as_present/auroc`)."""
    if selection == "weighted_loss":
        return {"head": None, "metric": "weighted_loss", "lower_is_better": True}
    if "/" not in selection:
        raise ValueError(f"`experiment.evaluation.selection` is `weighted_loss` or `<head>/<metric>`, not {selection!r}.")
    head, metric = selection.split("/", 1)
    if head not in specs:
        raise ValueError(f"Selection head {head!r} is not in `target_label` {list(specs)}.")
    task = specs[head]["task"]
    if metric not in TASK_METRICS[task]:
        raise ValueError(f"Selection metric {metric!r} is not reported for the {task} head {head!r}; "
                         f"choose one of {sorted(TASK_METRICS[task])}.")
    return {"head": head, "metric": metric, "lower_is_better": metric in LOWER_IS_BETTER}


def check_probe_preprocessing(saved_fingerprint, current, what):
    """Refuse to score a probe with other clip preprocessing (`temporal_padding`, `square`) than its fingerprint
    records in `settings.data`. A probe trained before these options used the defaults (black, no square)."""
    data = ((saved_fingerprint or {}).get("settings") or {}).get("data")
    clip_preprocessing.check_same(data, current, what, "`experiment.data.temporal_padding` and `square`")


def check_disjoint(datasets):
    """Refuse shared studies and shared patients; every split must carry patient ids."""
    names = list(datasets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(datasets[a].study_ids) & set(datasets[b].study_ids)
            if shared:
                raise ValueError(f"{len(shared)} studies are in both the {a} and the {b} split (e.g. "
                                 f"{sorted(map(str, shared))[:3]}): every study belongs to one split.")
            pa, pb = getattr(datasets[a], "patient_ids", None), getattr(datasets[b], "patient_ids", None)
            if pa is None or pb is None:
                raise ValueError(f"The {a} and {b} splits must both carry patient ids to check patient overlap.")
            if pa & pb:
                raise ValueError(f"{len(pa & pb)} patients are in both the {a} and the {b} split.")


# The training augmentation of the probe before it was configurable (ImageNet video-classification style:
# crops down to 8% of the frame, RandAugment with inversion, solarization and colour changes, random erasing).
# Configs without `experiment.data.augmentation` keep it, so their runs and fingerprints stay as they were.
LEGACY_AUGMENTATION = {"random_resize_scale": (0.08, 1.0), "random_resize_aspect_ratio": (0.75, 4 / 3),
                       "reprob": 0.25, "auto_augment": True}


def augmentation_options(augmentation):
    """The training-transform options of `experiment.data.augmentation` ({random_resize_scale: [lo, hi],
    random_resize_aspect_ratio: [lo, hi], reprob, auto_augment}), missing keys from `LEGACY_AUGMENTATION`.
    Evaluation always resizes and centre-crops; these only shape training reads."""
    if augmentation is None:
        return dict(LEGACY_AUGMENTATION)
    if not isinstance(augmentation, dict):
        raise ValueError("`experiment.data.augmentation` is a mapping of training-transform options.")
    unknown = sorted(set(augmentation) - set(LEGACY_AUGMENTATION))
    if unknown:
        raise ValueError(f"`experiment.data.augmentation` has unknown keys {unknown}; "
                         f"known: {sorted(LEGACY_AUGMENTATION)}.")
    out = dict(LEGACY_AUGMENTATION)
    for key in ("random_resize_scale", "random_resize_aspect_ratio"):
        if key in augmentation:
            lo, hi = (float(v) for v in augmentation[key])
            if not 0 < lo <= hi or (key == "random_resize_scale" and hi > 1):
                raise ValueError(f"`augmentation.{key}` must be [lo, hi] with 0 < lo <= hi"
                                 f"{' <= 1' if key == 'random_resize_scale' else ''}, not {augmentation[key]!r}.")
            out[key] = (lo, hi)
    if "reprob" in augmentation:
        out["reprob"] = float(augmentation["reprob"])
        if not 0 <= out["reprob"] <= 1:
            raise ValueError("`augmentation.reprob` is a probability in [0, 1].")
    if "auto_augment" in augmentation:
        if not isinstance(augmentation["auto_augment"], bool):
            raise ValueError("`augmentation.auto_augment` is true or false.")
        out["auto_augment"] = augmentation["auto_augment"]
    return out


def resolve_class_weights(specs, train_targets, args_classifier):
    """Add `class_weight` to the specs of the heads `experiment.classifier.class_weights` names, in place.

    `class_weights` is `auto` (every binary and classification head) or {head: auto | value}: a binary head's
    value is its BCE `pos_weight`, a classification head's a list with one weight per class. `auto` is the
    inverse prevalence on the train split (binary: negatives / positives; classification: largest class count
    / class count), capped at `class_weight_cap` (default 10) so a head with a handful of positives does not
    dominate. Heads not named keep unweighted losses and their specs (and fingerprints) unchanged."""
    config = args_classifier.get("class_weights")
    if config is None:
        return
    cap = float(args_classifier.get("class_weight_cap", 10.0))
    if not cap >= 1:
        raise ValueError("`class_weight_cap` must be at least 1.")
    weighted = [n for n, s in specs.items() if s["task"] != "regression"]
    if config == "auto":
        config = {name: "auto" for name in weighted}
    if not isinstance(config, dict):
        raise ValueError("`experiment.classifier.class_weights` is `auto` or {head: auto | value}.")
    for name, value in config.items():
        if name not in specs:
            raise ValueError(f"`class_weights` names head {name!r} that `target_label` does not list.")
        spec = specs[name]
        if spec["task"] == "regression":
            raise ValueError(f"`class_weights.{name}`: regression heads take no class weights.")
        if value == "auto":
            values = train_targets[:, list(specs).index(name)]
            values = values[np.isfinite(values)].astype(int)
            counts = np.bincount(values, minlength=2 if spec["task"] == "binary" else spec["outputs"])
            if spec["task"] == "binary":
                weight = [min(cap, counts[0] / counts[1]) if counts[1] else 1.0]
            else:
                weight = [min(cap, counts.max() / c) if c else 1.0 for c in counts]
            weight = [round(max(1.0, float(w)), 4) for w in weight]
        else:
            weight = [float(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
        expected = 1 if spec["task"] == "binary" else spec["outputs"]
        if len(weight) != expected or not all(np.isfinite(w) and w > 0 for w in weight):
            raise ValueError(f"`class_weights.{name}` needs {expected} positive weight(s), not {value!r}.")
        spec["class_weight"] = weight


def target_normalization(specs, train_targets, args_classifier):
    """{head: {mean, std}} for the regression heads: `experiment.classifier.target_mean` and
    `target_std` ({head: value}) when given, else the train split's statistics (population std)."""
    means = args_classifier.get("target_mean") or {}
    stds = args_classifier.get("target_std") or {}
    if not isinstance(means, dict) or not isinstance(stds, dict):
        raise ValueError("`target_mean` and `target_std` are per head: {head: value}.")
    out = {}
    for i, (name, spec) in enumerate(specs.items()):
        if spec["task"] != "regression":
            continue
        values = train_targets[:, i]
        values = values[np.isfinite(values)]
        if name in means or name in stds:
            if name not in means or name not in stds:
                raise ValueError(f"Set both `target_mean.{name}` and `target_std.{name}`, or neither.")
            mean, std = float(means[name]), float(stds[name])
        else:
            if values.size == 0:
                raise ValueError(f"No training study has a value of `{name}`, so it cannot be normalized.")
            mean, std = float(values.mean()), float(values.std(ddof=0))
        if not (np.isfinite(mean) and np.isfinite(std) and std > 0):
            raise ValueError(f"`{name}` normalization must be finite with a positive std, not ({mean}, {std}).")
        out[name] = {"mean": mean, "std": std}
    return out


def normalize_targets(targets, specs, normalization):
    """z-score the regression columns of `targets` [B, heads] (a tensor), in place on a copy."""
    out = targets.clone()
    for i, name in enumerate(specs):
        if name in normalization:
            out[:, i] = (out[:, i] - normalization[name]["mean"]) / normalization[name]["std"]
    return out


def shared(rank, world_size, device, compute):
    """`compute()` on rank 0, sent to every rank; a failure on rank 0 stops every rank."""
    value, error = None, None
    if rank == 0:
        try:
            value = compute()
        except Exception as e:
            error = e
    if any_rank_failed(error is not None, device=device):
        if error is not None:
            raise error
        raise RuntimeError("Rank 0 failed while preparing the run.")
    holder = [value]
    if dist.is_available() and dist.is_initialized() and world_size > 1:
        dist.broadcast_object_list(holder, src=0)
    return holder[0]


def probe_lr_groups(probe, pooler_lr_scale):
    """[(parameters, lr scale)] of a probe: the pooling layers (everything but the heads) at `pooler_lr_scale`
    times the heads' learning rate, as DeepCORO_CLIP's attention_lr / head_lr; one group when None."""
    params = [p for p in probe.parameters() if p.requires_grad]
    if pooler_lr_scale is None:
        return [(params, 1.0)]
    heads = {id(p) for p in getattr(probe, "module", probe).heads.parameters()}
    return [([p for p in params if id(p) in heads], 1.0),
            ([p for p in params if id(p) not in heads], float(pooler_lr_scale))]


def encoder_lr_groups(encoder, trainable_blocks, layer_decay):
    """[(parameters, lr scale)] of the encoder's trainable blocks: with `layer_decay` d, the top block (and the
    output norm) at 1, the next at d, then d^2, ... (layer-wise learning-rate decay); one group when None."""
    params = [p for p in encoder.parameters() if p.requires_grad]
    if layer_decay is None:
        return [(params, 1.0)]
    vit = getattr(getattr(encoder, "module", encoder), "model", getattr(encoder, "module", encoder))
    blocks = list(vit.blocks)[len(vit.blocks) - trainable_blocks:]
    groups, seen = [], set()
    for depth, block in enumerate(reversed(blocks)):
        block_params = [p for p in block.parameters() if p.requires_grad]
        seen.update(id(p) for p in block_params)
        groups.append((block_params, float(layer_decay) ** depth))
    rest = [p for p in params if id(p) not in seen]   # the output norm: with the top block
    if rest:
        groups[0] = (groups[0][0] + rest, 1.0)
    return groups


def init_opt(probes, opt_kwargs, iterations_per_epoch, num_epochs, lr_groups=None):
    """One AdamW per probe (or encoder) with a warmup-cosine schedule. `lr_groups(module)` gives
    [(parameters, lr scale)] param groups; by default all trainable parameters at scale 1."""
    optimizers, schedulers, wd_schedulers = [], [], []
    for probe, kwargs in zip(probes, opt_kwargs):
        groups = lr_groups(probe) if lr_groups is not None else [([p for p in probe.parameters() if p.requires_grad], 1.0)]
        param_groups = [{
            "params": params,
            "mc_warmup_steps": int(kwargs["warmup"] * iterations_per_epoch),
            "mc_start_lr": kwargs["start_lr"] * scale, "mc_ref_lr": kwargs["ref_lr"] * scale,
            "mc_final_lr": kwargs["final_lr"] * scale,
            "mc_ref_wd": kwargs["ref_wd"], "mc_final_wd": kwargs["final_wd"],
        } for params, scale in groups if params]
        optimizers.append(torch.optim.AdamW(param_groups))
        schedulers.append(WarmupCosineLRSchedule(optimizers[-1], T_max=int(num_epochs * iterations_per_epoch)))
        wd_schedulers.append(CosineWDSchedule(optimizers[-1], T_max=int(num_epochs * iterations_per_epoch)))
    return optimizers, schedulers, wd_schedulers


# --------------------------------------------------------------------------------------------- #
# Forward passes
# --------------------------------------------------------------------------------------------- #

def encode(encoder, clips, clip_indices, device, use_bfloat16, grad=False):
    """The encoder's tokens for a batch of studies: clips [B, slots*clips, C, T, H, W] ->
    [B, slots*clips*tokens, D], slot by slot. Without `grad` (a frozen encoder) no graph is kept."""
    clips = clips.to(device, non_blocking=True)
    clip_indices = clip_indices.to(device, non_blocking=True)
    x = [[clips[:, j]] for j in range(clips.shape[1])]
    indices = [clip_indices[:, j] for j in range(clip_indices.shape[1])]
    with torch.set_grad_enabled(grad), autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
        return encoder(x, indices)[0]


def train_one_epoch(device, encoder, probes, optimizers, schedulers, wd_schedulers, loader, use_bfloat16, specs,
                    normalization, encoder_trainable=False, world_size=1, clip_grad=None):
    """One pass over the training studies for every probe (and the encoder's trainable blocks,
    with the encoder in training mode). Each head's loss is the mean over the labeled studies of
    the global batch (the present targets are counted over every rank). With `clip_grad`, the
    gradients of every optimizer's parameters are scaled together to that norm at most. Returns
    each probe's mean loss and each probe's mean loss per head, averaged over the studies of
    every rank."""
    for p in probes:
        p.train()
    encoder.train(mode=encoder_trainable)
    region = isinstance(probes[0], RegionStudyProbe)
    loss_meters = [AverageMeter() for _ in probes]
    head_meters = [{h: AverageMeter() for h in specs} for _ in probes]
    for itr, batch in enumerate(loader):
        clips, targets, video_mask, clip_indices, view_ids, *extra = batch
        metadata = {k: v.to(device, non_blocking=True) for k, v in (extra[0] if extra else {}).items()}
        if not region:
            features = encode(encoder, clips, clip_indices, device, use_bfloat16, grad=encoder_trainable)
        video_mask = video_mask.to(device, non_blocking=True)
        view_ids = view_ids.to(device, non_blocking=True)
        targets = normalize_targets(targets, specs, normalization).to(device, non_blocking=True)
        # Present targets per head over every rank, so each head's loss is normalized the same way
        # on every rank whatever the sampler gave each one.
        local_counts = torch.isfinite(targets).sum(dim=0).to(torch.float64)
        global_counts = AllReduceSum.apply(local_counts.clone()).cpu().tolist()
        counts = {name: int(c) for name, c in zip(specs, global_counts)}
        batch_losses, batch_parts = [], []
        for probe in probes:
            if region:
                loss, parts = region_backward(encoder, probe, clips, clip_indices, video_mask, targets, specs,
                                              counts, device, use_bfloat16)
            else:
                with autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                    outputs = probe(features, video_mask, view_ids, **metadata)
                loss, parts = multitask_loss(specs, outputs, targets, counts=counts, world_size=world_size)
            batch_losses.append(loss)
            batch_parts.append(parts)
        local = any(not bool(torch.isfinite(loss.detach()).item()) for loss in batch_losses)
        if any_rank_failed(local, device=device):
            raise FloatingPointError("Non-finite probe loss; stopping all ranks before the optimizer update.")
        [s.step() for s in schedulers]
        [w.step() for w in wd_schedulers]
        if not region:  # a region probe's gradients are already there (`region_backward`).
            for loss in batch_losses:
                loss.backward()
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]], clip_grad)
        for optimizer in optimizers:  # the probes', then the encoder's when it trains.
            optimizer.step()
            optimizer.zero_grad()

        # Sum over the ranks' studies, then divide by their count. Each rank's loss is already
        # scaled by `world_size` / global count, so the rank-sum of losses is the global mean.
        with torch.no_grad():
            count = float(targets.shape[0])
            values = [count] + [float(loss.detach()) for loss in batch_losses]
            for parts in batch_parts:
                for h in specs:
                    values += [float(parts[h][0].detach()), float(parts[h][1])]
            totals = AllReduceSum.apply(torch.tensor(values, device=device, dtype=torch.float64)).cpu().tolist()
            n = totals[0]
            for meter, total in zip(loss_meters, totals[1:1 + len(probes)]):
                meter.update(total / world_size, n=n)
            rest = totals[1 + len(probes):]
            for i in range(len(probes)):
                for j, h in enumerate(specs):
                    s, c = rest[2 * (i * len(specs) + j)], rest[2 * (i * len(specs) + j) + 1]
                    if c > 0:
                        head_meters[i][h].update(s / c, n=c)
        if itr % 10 == 0:
            losses = np.array([m.avg for m in loss_meters])
            mem = torch.cuda.max_memory_allocated() / 1024.0**2 if device.type == "cuda" else 0.0
            logger.info("[%5d] loss %.4f [mean %.4f] [mem: %.2e]" % (itr, losses.min(), losses.mean(), mem))
    encoder.eval()
    return (np.array([m.avg for m in loss_meters]),
            [{h: (m.avg if m.count else float("nan")) for h, m in meters.items()} for meters in head_meters])


def region_backward(encoder, probe, clips, clip_indices, video_mask, targets, specs, counts, device, use_bfloat16):
    """The batch loss of a region probe and its gradients, one study at a time, so that only one
    study's two encoder passes are in memory. Each study's share of the batch loss (each head
    divided by its count over the batch, `counts`) is backpropagated at once; the gradients add
    up to the batch loss's. Returns the batch loss (detached) and each head's (sum, count), as
    `multitask_loss`. A study with a non-finite loss stops the batch before its backward pass,
    and the loss returned is non-finite."""
    total = torch.zeros((), device=device)
    sums = {h: [torch.zeros((), device=device), 0] for h in specs}
    for b in range(clips.shape[0]):
        with autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            outputs = probe(encoder, clips[b].to(device, non_blocking=True), video_mask[b],
                            clip_indices[b].to(device, non_blocking=True))
        loss, parts = multitask_loss(specs, outputs, targets[b:b + 1], counts=counts)
        total = total + loss.detach()
        if not bool(torch.isfinite(loss.detach()).item()):
            break
        loss.backward()
        for h, (value, count) in parts.items():
            sums[h][0] = sums[h][0] + value.detach()
            sums[h][1] += count
    return total, {h: (value, count) for h, (value, count) in sums.items()}


class _EachStudyOnce(torch.utils.data.Dataset):
    """Some of a `VideoStudyDataset`'s studies, each read once and returned with its index; a
    study whose videos cannot be read gives `None` (`get_item_study`) instead of being replaced.
    Any other error (a transform or shape problem) propagates and stops the evaluation."""

    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        return index, self.dataset.get_item_study(index)


def _collate_loaded(batch):
    loaded = [(index, item) for index, item in batch if item is not None]
    failed = [index for index, item in batch if item is None]
    if not loaded:
        return [], None, failed
    return [index for index, _ in loaded], default_collate([item for _, item in loaded]), failed


def score_studies(device, encoder, probes, dataset, batch_size, num_workers, use_bfloat16, specs, normalization,
                  rank, world_size, num_bags=1):
    """Average deterministic bags in prediction space; keep variability for failure analysis."""
    results = []
    for bag in range(num_bags):
        bag_dataset = copy.copy(dataset)
        bag_dataset.eval_bag_index = bag
        results.append(_score_studies_once(device, encoder, probes, bag_dataset, batch_size, num_workers,
                                           use_bfloat16, specs, normalization, rank, world_size))
    if num_bags == 1:
        return results[0]
    return [aggregate_bags([r[p] for r in results], specs, normalization) for p in range(len(probes))]


def aggregate_bags(bags, specs, normalization):
    # Require all requested bags for a study: otherwise an ensemble would silently use
    # different bag counts across patients. Report any failed bag as a failed study.
    common = sorted(set.intersection(*(set(b["indices"]) for b in bags)))
    if not common:
        raise RuntimeError("No study loaded successfully in every evaluation bag.")
    positions = [{int(i): j for j, i in enumerate(b["indices"])} for b in bags]
    outputs, variability = {}, {}
    for name, spec in specs.items():
        raw = np.stack([b["outputs"][name][[pos[i] for i in common]] for b, pos in zip(bags, positions)])
        if spec["task"] == "binary":
            values = 1 / (1 + np.exp(-np.clip(raw, -700, 700)))
            mean = np.clip(values.mean(0), 1e-12, 1 - 1e-12)
            outputs[name] = np.log(mean) - np.log1p(-mean)
        elif spec["task"] == "classification":
            values = np.exp(raw - raw.max(-1, keepdims=True))
            values /= values.sum(-1, keepdims=True)
            outputs[name] = np.log(np.maximum(values.mean(0), 1e-12))
        else:
            values = raw * normalization[name]["std"] + normalization[name]["mean"]
            outputs[name] = raw.mean(0)
        outputs[name][~np.isfinite(raw).all(axis=(0, 2))] = np.nan
        variability[name] = values.std(0)
    return {"indices": np.asarray(common),
            "targets": bags[0]["targets"][[positions[0][i] for i in common]], "outputs": outputs,
            "failed": sorted(set.union(*(set(b["failed"]) for b in bags))),
            "prediction_std": variability, "num_bags": len(bags)}


def _score_studies_once(device, encoder, probes, dataset, batch_size, num_workers, use_bfloat16, specs, normalization,
                        rank, world_size):
    """Score every study of `dataset` exactly once with each probe (each rank every `world_size`-th
    study; results gathered on every rank). Returns, per probe, a dict with the studies' indices
    (dataset order), their raw `targets` [n, heads], `outputs` {head: [n, outputs]} (raw head
    outputs) and the `failed` study indices."""
    modules = [getattr(p, "module", p) for p in probes]
    for m in modules:
        m.eval()
    encoder.eval()
    loader = torch.utils.data.DataLoader(_EachStudyOnce(dataset, range(rank, len(dataset), world_size)),
                                         batch_size=batch_size, num_workers=num_workers, collate_fn=_collate_loaded,
                                         pin_memory=True)
    indices, targets, failed = [], [], []
    outputs = [{h: [] for h in specs} for _ in modules]
    for batch_indices, data, batch_failed in loader:
        failed += batch_failed
        if data is None:
            continue
        clips, batch_targets, video_mask, clip_indices, view_ids, *extra = data
        metadata = {k: v.to(device, non_blocking=True) for k, v in (extra[0] if extra else {}).items()}
        video_mask = video_mask.to(device, non_blocking=True)
        view_ids = view_ids.to(device, non_blocking=True)
        if isinstance(modules[0], RegionStudyProbe):  # the probe runs the encoder, one study at a time.
            with torch.no_grad(), autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                for m, out in zip(modules, outputs):
                    for b in range(clips.shape[0]):
                        study = m(encoder, clips[b].to(device, non_blocking=True), video_mask[b],
                                  clip_indices[b].to(device, non_blocking=True))
                        for h, value in study.items():
                            out[h] += value.float().cpu().tolist()
            indices += batch_indices
            targets += batch_targets.tolist()
            continue
        features = encode(encoder, clips, clip_indices, device, use_bfloat16)
        with torch.no_grad(), autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            for m, out in zip(modules, outputs):
                for h, value in m(features, video_mask, view_ids, **metadata).items():
                    out[h] += value.float().cpu().tolist()
        indices += batch_indices
        targets += batch_targets.tolist()

    local = (indices, targets, outputs, failed)
    if dist.is_available() and dist.is_initialized() and world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]
    indices = [i for g in gathered for i in g[0]]
    failed = sorted(i for g in gathered for i in g[3])
    if len(set(indices)) != len(indices) or len(indices) + len(failed) != len(dataset):
        raise RuntimeError(f"Scored {len(indices)} and failed {len(failed)} of {len(dataset)} studies: every study "
                           "should be scored or failed exactly once.")
    if not indices:
        raise RuntimeError(f"None of the {len(dataset)} studies could be read.")
    order = np.argsort(indices)
    n = len(order)
    targets = np.asarray([t for g in gathered for t in g[1]], dtype=float).reshape(n, -1)[order]
    results = []
    for p in range(len(modules)):
        out = {h: np.asarray([v for g in gathered for v in g[2][p][h]], dtype=float).reshape(n, -1)[order]
               for h in specs}
        results.append({"indices": np.asarray(indices)[order], "targets": targets, "outputs": out, "failed": failed})
    return results


# --------------------------------------------------------------------------------------------- #
# Metrics, selection and predictions
# --------------------------------------------------------------------------------------------- #

def head_metrics(spec, target, output, normalization=None):
    """The metrics of one head over the studies whose target is present. `target`: [n] raw;
    `output`: [n, outputs] raw head outputs. Regression: MAE, RMSE, R^2, Pearson r and bias in
    the target's units; binary: AUROC, AUPRC and accuracy at 0.5; classification: accuracy and
    the one-vs-rest AUROC averaged over the classes present. Every head reports its loss (the
    training criterion) and `n`."""
    valid = np.isfinite(target)
    y, out = target[valid], output[valid]
    invalid = int((~np.isfinite(out).all(axis=1)).sum())
    if invalid:
        metrics = {k: float("nan") for k in TASK_METRICS[spec["task"]]}
        metrics.update(n=int(y.size), nonfinite_outputs=invalid)
        return metrics
    if spec["task"] == "regression":
        z = (y - normalization["mean"]) / normalization["std"]
        prediction = out[:, 0] * normalization["std"] + normalization["mean"]
        metrics = probe_metrics.regression(y, prediction)
    elif spec["task"] == "binary":
        z = y
        prob = 1.0 / (1.0 + np.exp(-out[:, 0]))
        metrics = {"n": int(y.size), "auroc": probe_metrics.auroc(y > 0.5, prob),
                   "auprc": probe_metrics.average_precision(y > 0.5, prob),
                   "acc": float(((prob > 0.5) == (y > 0.5)).mean()) if y.size else float("nan"),
                   "prevalence": float((y > 0.5).mean()) if y.size else float("nan")}
    else:
        z = y
        predicted = out.argmax(axis=1) if y.size else np.zeros(0)
        prob = np.exp(out - out.max(axis=1, keepdims=True)) if y.size else out
        prob = prob / prob.sum(axis=1, keepdims=True) if y.size else prob
        present = sorted(set(y.astype(int).tolist()))
        aurocs = [probe_metrics.auroc(y == c, prob[:, c]) for c in present]
        aurocs = [a for a in aurocs if np.isfinite(a)]
        metrics = {"n": int(y.size), "acc": float((predicted == y).mean()) if y.size else float("nan"),
                   "auroc": float(np.mean(aurocs)) if aurocs else float("nan")}
    loss, count = head_loss(spec, torch.as_tensor(out, dtype=torch.float32), torch.as_tensor(z, dtype=torch.float32))
    metrics["loss"] = float(loss) / count if count else float("nan")
    return metrics


def evaluate(scored, specs, normalization, selection_rule):
    """Per-head metrics of one probe's scores, and its selection score (lower is better)."""
    heads = {name: head_metrics(spec, scored["targets"][:, i], scored["outputs"][name], normalization.get(name))
             for i, (name, spec) in enumerate(specs.items())}
    if selection_rule["head"] is None:
        terms = [spec["weight"] * heads[name]["loss"] for name, spec in specs.items() if heads[name]["n"] > 0]
        score = float(sum(terms)) if terms else float("nan")
    else:
        value = heads[selection_rule["head"]][selection_rule["metric"]]
        score = float(value) if selection_rule["lower_is_better"] else -float(value)
    if any(m.get("nonfinite_outputs", 0) for m in heads.values()):
        score = float("nan")
    result = {"score": score, "heads": heads, "studies": int(len(scored["indices"])), "failed": len(scored["failed"])}
    if "prediction_std" in scored:
        result["num_bags"] = scored["num_bags"]
        result["mean_bag_prediction_std"] = {h: float(v.mean()) for h, v in scored["prediction_std"].items()}
    return result


def prediction_table(scored, dataset, specs, normalization):
    """One row per scored study: its id, and each head's label and prediction (regression: in
    the target's units; binary: the probability; classification: the class and its probabilities)."""
    table = {"study_id": [dataset.study_ids[i] for i in scored["indices"]]}
    for i, (name, spec) in enumerate(specs.items()):
        out = scored["outputs"][name]
        table[f"{name}_label"] = scored["targets"][:, i]
        if spec["task"] == "regression":
            table[f"{name}_prediction"] = out[:, 0] * normalization[name]["std"] + normalization[name]["mean"]
        elif spec["task"] == "binary":
            table[f"{name}_prediction"] = 1.0 / (1.0 + np.exp(-out[:, 0]))
        else:
            prob = np.exp(out - out.max(axis=1, keepdims=True))
            prob = prob / prob.sum(axis=1, keepdims=True)
            table[f"{name}_prediction"] = out.argmax(axis=1)
            for c in range(out.shape[1]):
                table[f"{name}_prob_{c}"] = prob[:, c]
        if "prediction_std" in scored:
            std = scored["prediction_std"][name]
            for c in range(std.shape[1]):
                suffix = f"_{c}" if spec["task"] == "classification" else ""
                table[f"{name}_bag_std{suffix}"] = std[:, c]
    return pd.DataFrame(table)


# --------------------------------------------------------------------------------------------- #
# Checkpoints, records and the test
# --------------------------------------------------------------------------------------------- #

def save_checkpoint(folder, probes, optimizers, epoch, val, scores, best_score, best_epoch, best_probe, normalization,
                    specs, fingerprint, opt_kwargs, selection, world_size, is_best, rank, device, encoder=None):
    """Save `latest.pt` (and `best.pt` when selected): the probes, every optimizer (the encoder's
    last when it trains), the fine-tuned encoder when it trains, the epoch's validation metrics,
    the selection state, the normalization, the fingerprint and each rank's random number state."""
    rng_states = gather_rng_states(world_size)  # on every rank, before rank 0 saves.
    save_dict = {
        "probes": [p.state_dict() for p in probes],
        "opt": [o.state_dict() for o in optimizers],
        "encoder": None if encoder is None else encoder.state_dict(),
        "epoch": epoch,
        "world_size": world_size,
        "val": val,                                   # every probe's validation metrics for this epoch.
        "val_score_per_probe": np.asarray(scores, dtype=float).tolist(),
        "best_score": float(best_score), "best_epoch": best_epoch, "best_probe": best_probe,
        "selection": selection,
        "normalization": normalization, "heads": specs,
        "fingerprint": fingerprint, "rng_states": rng_states, "opt_grid": opt_kwargs,
    }
    error = None
    if rank == 0:
        try:
            if is_best:
                save_atomically(save_dict, os.path.join(folder, "best.pt"))
                logger.info(f"Generated new best probe: {os.path.join(folder, 'best.pt')}")
            save_atomically(save_dict, os.path.join(folder, "latest.pt"))
        except Exception as exc:
            error = exc
    if any_rank_failed(error is not None, device=device):
        if error is not None:
            raise error
        raise RuntimeError("Rank 0 could not save the probe checkpoint; stopping every rank.")


def load_probe_checkpoint(path, mmap=False):
    """A probe checkpoint (`latest.pt`, `best.pt`) as `save_checkpoint` wrote it: tensors and plain
    containers only, so it is read with `weights_only=True` (the default only from torch 2.6) and a
    file holding anything else, such as pickled code from an untrusted folder, is refused, not run."""
    return robust_checkpoint_loader(path, map_location=torch.device("cpu"), weights_only=True, mmap=mmap)


def load_checkpoint(path, probes, optimizers, encoder=None):
    """Resume the probes, the optimizers and, when it trains, the encoder from `path`."""
    checkpoint = load_probe_checkpoint(path)
    for p, state in zip(probes, checkpoint["probes"]):
        p.load_state_dict(state)
    if len(checkpoint["opt"]) != len(optimizers):
        raise ValueError(f"{path} holds {len(checkpoint['opt'])} optimizers, this run {len(optimizers)}: the probe "
                         "was trained with another encoder-training setting.")
    for o, state in zip(optimizers, checkpoint["opt"]):
        o.load_state_dict(state)
    if encoder is not None:
        if checkpoint.get("encoder") is None:
            raise ValueError(f"{path} holds no fine-tuned encoder, but this run trains the encoder.")
        encoder.load_state_dict(checkpoint["encoder"])
    epoch = int(checkpoint["epoch"])
    logger.info(f"Resumed the probes and optimizers from epoch {epoch} of {path}")
    keys = ("best_score", "best_epoch", "best_probe", "fingerprint", "rng_states")
    return epoch, {k: checkpoint[k] for k in keys if k in checkpoint}


def describe_run(args_eval, checkpoint, manifests, fingerprint, seed, parameter_counts, opt_kwargs, batch_size,
                 world_size, num_epochs, specs, normalization, selection, datasets):
    """The run's record without filesystem paths: code version, encoder and manifest identities,
    split sizes, heads, normalization, optimization, protocol and selection."""
    commit, dirty = provenance.git_state()
    files = {}
    for name, path in manifests.items():
        if path and os.path.exists(path):
            with open(path) as f:
                rows = sum(1 for line in f if line.strip())
            files[name] = {"file": os.path.basename(path), "sha256": fingerprint["manifests_sha256"][name], "rows": rows}
    meta = args_eval.get("meta") or {}
    return {
        "experiment": meta.get("wandb_run_name") or args_eval.get("tag"),
        "git_commit": commit, "git_dirty": dirty, "seed": seed,
        "encoder_checkpoint": {"file": os.path.basename(checkpoint), "sha256": fingerprint["encoder_sha256"]},
        "manifests": files,
        "splits": {split: {"studies": len(ds), "videos": sum(len(s[1]) for s in ds.studies),
                           "selection": SELECTION[ds.selection], "eval_seed": ds.eval_seed}
                   for split, ds in datasets.items()},
        "study_probe": fingerprint["settings"]["classifier"],
        # always explicit here, also on the defaults (the fingerprint holds only values that differ from them)
        "preprocessing": clip_preprocessing.read(fingerprint["settings"]["data"]),
        "evaluation": fingerprint["settings"]["evaluation"], "bags": fingerprint["settings"].get("bags"),
        "heads": specs, "normalization": normalization, "parameters": parameter_counts,
        "optimization": {"optimizer": "AdamW", "lr_schedule": "linear warmup from start_lr, then cosine to final_lr",
                         "weight_decay_schedule": "cosine from weight_decay to final_weight_decay",
                         "epochs": num_epochs, "batch_size_per_gpu": batch_size, "world_size": world_size,
                         "global_batch_size": batch_size * world_size, "probes": opt_kwargs},
        "protocol": PROTOCOL, "selection": selection,
    }


def save_run_record(folder, args_eval, run_info, fresh):
    path = os.path.join(folder, "params-probe.yaml")
    text = yaml.safe_dump(args_eval, sort_keys=False)
    if not fresh and os.path.exists(path):
        with open(path) as f:
            if f.read() != text:
                logger.warning(f"The config differs from the one this probe started with; {path} keeps the original.")
        return
    with open(path, "w") as f:
        f.write(text)
    with open(os.path.join(folder, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)


def check_finished(folder, num_epochs):
    """Refuse to test a probe that has not finished, or whose `best.pt` is not the recorded best."""
    def saved(name):
        path = os.path.join(folder, name)
        return load_probe_checkpoint(path, mmap=True) if os.path.exists(path) else {}

    latest = saved("latest.pt")
    done = latest.get("epoch", 0)
    if done < num_epochs:
        raise RuntimeError(f"The probe has finished {done} of {num_epochs} epochs; test it once it is complete.")
    best = saved("best.pt")
    if (best.get("epoch"), best.get("best_score")) != (latest.get("best_epoch"), latest.get("best_score")):
        raise RuntimeError(f"`best.pt` holds epoch {best.get('epoch')}, but training selected epoch "
                           f"{latest.get('best_epoch')}: the folder does not hold the selected probe.")


def publish_new_folder(path, files):
    """Write `files` ({name: text}) as the new folder `path`, all or nothing. They are written into a private
    temporary folder beside it, through that folder's descriptor and refusing links, and the folder is renamed
    to `path` only once complete; on any error it is removed, so a failed attempt never blocks a retry.
    Refuses a `path` that exists (a folder, file or link), also one that appeared meanwhile."""
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".{os.path.basename(path)}.", suffix=".partial", dir=parent)
    try:
        directory = os.open(tmp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for name, text in files.items():
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
                with os.fdopen(fd, "w", newline="") as f:
                    f.write(text)
        finally:
            os.close(directory)
        if os.path.lexists(path):
            raise FileExistsError(f"`rescore.out` {path} appeared while scoring: nothing written there.")
        os.rename(tmp, path)  # fails on a non-empty folder or a non-folder that appeared since the check
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _head_values(scored, specs, normalization, name):
    """(labels, score) of one head over the studies with a label: regression in the target's units, binary the
    positive probability, classification the class probabilities [n, classes]."""
    i = list(specs).index(name)
    y, out = scored["targets"][:, i], scored["outputs"][name]
    valid = np.isfinite(y) & np.isfinite(out).all(axis=1)
    y, out = y[valid], out[valid]
    task = specs[name]["task"]
    if task == "regression":
        return y, out[:, 0] * normalization[name]["std"] + normalization[name]["mean"]
    if task == "binary":
        return y, 1.0 / (1.0 + np.exp(-out[:, 0]))
    prob = np.exp(out - out.max(axis=1, keepdims=True))
    return y, prob / prob.sum(axis=1, keepdims=True)


def youden_probability_threshold(labels, prob):
    """The probability threshold (positive when prob >= t) that maximizes sensitivity + specificity - 1;
    ties go to the threshold closest to 0.5. None when the labels hold one class."""
    pos = np.asarray(labels) > 0.5
    if not pos.any() or pos.all():
        return None
    u = np.unique(prob)
    candidates = np.r_[(u[:-1] + u[1:]) / 2.0, u[-1] + 1e-6] if u.size > 1 else u
    flagged = np.asarray(prob)[None, :] >= candidates[:, None]
    j = (flagged & pos).sum(1) / pos.sum() + (~flagged & ~pos).sum(1) / (~pos).sum() - 1.0
    ties = candidates[np.isclose(j, j.max())]
    return float(ties[np.argmin(np.abs(ties - 0.5))])


def operating_points(val_scored, test_scored, specs, normalization):
    """Each binary head's Youden threshold chosen on validation, and the test's sensitivity, specificity,
    PPV and NPV at it (the threshold is never tuned on test)."""
    out = {}
    for name, spec in specs.items():
        if spec["task"] != "binary":
            continue
        threshold = youden_probability_threshold(*_head_values(val_scored, specs, normalization, name))
        if threshold is None:
            continue
        y, prob = _head_values(test_scored, specs, normalization, name)
        pos, flagged = y > 0.5, prob >= threshold
        tp, fp = int((flagged & pos).sum()), int((flagged & ~pos).sum())
        tn, fn = int((~flagged & ~pos).sum()), int((~flagged & pos).sum())
        ratio = lambda a, b: float(a / (a + b)) if a + b else float("nan")
        out[name] = {"threshold": threshold, "sensitivity": ratio(tp, fn), "specificity": ratio(tn, fp),
                     "ppv": ratio(tp, fp), "npv": ratio(tn, fn), "tp": tp, "fp": fp, "tn": tn, "fn": fn}
    return out


def _bootstrap_metric(spec, y, score):
    """The bootstrapped metric of one head: MAE and Pearson r (regression), AUROC (binary), mean one-vs-rest
    AUROC over the classes present (classification)."""
    if spec["task"] == "regression":
        r = float(np.corrcoef(y, score)[0, 1]) if y.size > 1 and y.std() > 0 and score.std() > 0 else float("nan")
        return {"mae": float(np.abs(score - y).mean()) if y.size else float("nan"), "pearson_r": r}
    if spec["task"] == "binary":
        return {"auroc": probe_metrics.auroc(y > 0.5, score)}
    aurocs = [probe_metrics.auroc(y == c, score[:, c]) for c in sorted(set(y.astype(int).tolist()))]
    aurocs = [a for a in aurocs if np.isfinite(a)]
    return {"auroc": float(np.mean(aurocs)) if aurocs else float("nan")}


def bootstrap_intervals(scored, specs, normalization, num_samples=1000, seed=0, level=0.95):
    """95% percentile intervals of each head's main metrics, resampling the scored studies with replacement
    (one study per draw; the cohort holds one study per patient, so this is a patient bootstrap there)."""
    if num_samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    n = len(scored["indices"])
    draws = [rng.integers(0, n, n) for _ in range(num_samples)]
    out = {}
    for name, spec in specs.items():
        i = list(specs).index(name)
        y_all, out_all = scored["targets"][:, i], scored["outputs"][name]
        samples = {}
        for draw in draws:
            sub = {"targets": y_all[draw][:, None], "outputs": {name: out_all[draw]}}
            y, score = _head_values(sub, {name: spec}, normalization, name)
            for k, v in _bootstrap_metric(spec, y, score).items():
                samples.setdefault(k, []).append(v)
        point = _bootstrap_metric(spec, *_head_values(scored, specs, normalization, name))
        lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
        out[name] = {k: {"value": point[k], "low": float(np.nanpercentile(v, lo)), "high": float(np.nanpercentile(v, hi))}
                     for k, v in samples.items() if np.isfinite(v).any()}
    return out


def run_test(folder, probes, probe_names, val_dataset, test_dataset, num_epochs, fingerprint, selection_rule, run_info,
             wandb_run, step, device, encoder, batch_size, num_workers, use_bfloat16, specs, normalization, rank,
             world_size, trainable=False, val_only=False, num_bags=1, rescore_out=None, rescore_bags=None,
             external=None, bootstrap=1000):
    """Score validation and optionally the test with the probe and epoch chosen on validation (`best.pt`, with
    its fine-tuned encoder when the encoder trained), and write `test_metrics.json`,
    `test_predictions.csv` and `val_predictions.csv`. The prediction files list study ids, which
    can identify patients: keep them where the data is. With `rescore_out` (validation only), validation was
    built with other evaluation bags (`rescore_bags`: the run's and the rescore's), the run's own settings are
    checked as usual, and the outputs go to the new folder `rescore_out`. With `external` (a rescore's
    `{dataset, manifest}`), that dataset is scored in place of validation and the files are
    `external_metrics.json` and `external_predictions.csv`, the metrics under `external`."""
    if external is not None and rescore_out is None:
        raise ValueError("An external manifest is scored through a rescore (`rescore.out`).")
    name = "val" if external is None else "external"
    scored_dataset = val_dataset if external is None else external["dataset"]
    check_finished(folder, num_epochs)
    if not val_only and os.path.exists(os.path.join(folder, "test_metrics.json")):
        raise RuntimeError("This probe has already been tested (`test_metrics.json` exists); repeat testing only if "
                           "the previous evaluation was invalid.")
    if rescore_out is not None and not val_only:
        raise ValueError("A rescore scores validation only.")
    if rescore_out is not None and os.path.lexists(rescore_out):
        raise FileExistsError(f"`rescore.out` {rescore_out} already exists: a rescore writes a new folder.")
    checkpoint_path = os.path.join(folder, "best.pt")
    checkpoint = load_probe_checkpoint(checkpoint_path)
    # The clip preprocessing first, for a clearer message than the fingerprint's (which also holds it): validation,
    # test, a rescore and an external manifest are all read as the probe was trained.
    check_probe_preprocessing(checkpoint.get("fingerprint"), fingerprint["settings"]["data"], checkpoint_path)
    provenance.check_fingerprint(checkpoint.get("fingerprint"), fingerprint, checkpoint_path,
                                 ignore=("settings.world_size",))
    rescored = None
    if rescore_out is not None:
        rescored = {"run_folder": folder, "run_bags": rescore_bags["run"], "bags": rescore_bags["rescore"],
                    "changed": sorted(k for k in RESCORE_KEYS if rescore_bags["run"][k] != rescore_bags["rescore"][k])}
        if external is not None:
            rescored["external_manifest"] = external["manifest"]
    probe = int(checkpoint["best_probe"])
    module = getattr(probes[probe], "module", probes[probe])
    module.load_state_dict({k.removeprefix("module."): v for k, v in checkpoint["probes"][probe].items()})
    module.eval()
    if trainable:
        if checkpoint.get("encoder") is None:
            raise ValueError(f"{checkpoint_path} holds no fine-tuned encoder, but this config trains the encoder.")
        encoder.load_state_dict({k.removeprefix("module."): v for k, v in checkpoint["encoder"].items()})
        logger.info("Loaded the fine-tuned encoder of the selected epoch.")
    logger.info(f"Testing {probe_names[probe]} from epoch {checkpoint['epoch']} of {checkpoint_path}")

    def score(dataset):
        return score_studies(device, encoder, [module], dataset, batch_size, num_workers, use_bfloat16, specs,
                             normalization, rank, world_size, num_bags=num_bags)[0]

    val_scored = score(scored_dataset)
    test_scored = None if val_only else score(test_dataset)
    if rank != 0:
        return None
    val = evaluate(val_scored, specs, normalization, selection_rule)
    test = None if val_only else evaluate(test_scored, specs, normalization, selection_rule)
    val_table = prediction_table(val_scored, scored_dataset, specs, normalization)
    if rescore_out is None:
        val_table.to_csv(os.path.join(folder, "val_predictions.csv"), index=False)
    if not val_only:
        prediction_table(test_scored, test_dataset, specs, normalization).to_csv(
            os.path.join(folder, "test_predictions.csv"), index=False)
    result = {
        "selected_on": "validation", "selection": checkpoint.get("selection"),
        "checkpoint": checkpoint_path, "checkpoint_sha256": provenance.sha256(checkpoint_path),
        "epoch": int(checkpoint["epoch"]), "probe": probe, "probe_name": probe_names[probe],
        "val_score": float(checkpoint["best_score"]),
        name: val, "normalization": normalization,
        "run_info": run_info, "failed_rows": (val_scored if val_only else test_scored)["failed"],
        # How the probe was trained (from `best.pt`, with its GPU count), and how this scoring ran.
        "training_fingerprint": checkpoint.get("fingerprint"), "scoring_fingerprint": fingerprint,
    }
    if rescored is not None:
        result["rescore"] = rescored
    if not val_only:
        result["test"] = test
        # Test only: thresholds fixed on validation, and study-bootstrap 95% intervals (`evaluation.bootstrap`).
        result["test_operating_points"] = operating_points(val_scored, test_scored, specs, normalization)
        result["test_intervals"] = bootstrap_intervals(test_scored, specs, normalization, num_samples=bootstrap)
    prefix = ("selected_val" if external is None else "external") if val_only else "test"
    filename = f"{name}_metrics.json" if val_only else "test_metrics.json"
    if rescore_out is None:
        tmp = os.path.join(folder, filename + ".tmp")
        with open(tmp, "w") as f:
            json.dump(result, f, indent=2)
        os.replace(tmp, os.path.join(folder, filename))
    else:
        publish_new_folder(rescore_out, {f"{name}_predictions.csv": val_table.to_csv(index=False),
                                         filename: json.dumps(result, indent=2)})

    metrics_result = val if val_only else test
    scalars = {f"probe/{prefix}_epoch": result["epoch"], f"probe/{prefix}_probe": probe,
               f"probe/{prefix}/score": metrics_result["score"],
               f"probe/{prefix}/failed_studies": metrics_result["failed"]}
    for head, metrics in metrics_result["heads"].items():
        scalars.update({f"probe/{prefix}/{head}/{k}": float(v) for k, v in metrics.items()})
    for head, value in metrics_result.get("mean_bag_prediction_std", {}).items():
        scalars[f"probe/{prefix}/{head}/bag_std"] = value
    log_scalars(wandb_run, scalars, step=step)
    logger.info(f"{prefix} of {probe_names[probe]} (epoch {result['epoch']}): {json.dumps(metrics_result)}")
    return result
