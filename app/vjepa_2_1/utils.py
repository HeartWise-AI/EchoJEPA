# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
import os
import sys

import app.vjepa_2_1.models.predictor as vit_pred
import app.vjepa_2_1.models.vision_transformer as video_vit
import torch
import torch.nn.functional as F
import yaml
from app.vjepa_2_1.wrappers import MultiSeqWrapper, PredictorMultiSeqWrapper
from src.datasets.utils import clip_conditioning, frame_sampling
from src.datasets.utils.stills_check import run_record_entry as stills_run_record_entry
from src.masks.utils import apply_masks
from src.utils.checkpoint_loader import robust_checkpoint_loader
from src.utils.schedulers import (
    CosineWDSchedule,
    LinearDecaySchedule,
    WarmupCosineSchedule,
)

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def normalize_and_concat(tensor, embed_dim):
    """Split tensor into chunks of size `embed_dim` along the last axis (one per
    distilled encoder layer), apply LayerNorm to each chunk, then concatenate back."""
    chunks = [
        F.layer_norm(chunk, (embed_dim,)) for chunk in tensor.split(embed_dim, dim=-1)
    ]
    return torch.cat(chunks, dim=-1)


def normalize_nested(nested, embed_dim):
    """Apply normalize_and_concat to every tensor of nested lists.

    Upstream always descended three list levels, but the predictor returns two
    ([clip length][mask] -> tensor), so it iterated over batch rows and failed.
    """
    if isinstance(nested, torch.Tensor):
        return normalize_and_concat(nested, embed_dim)
    return [normalize_nested(x, embed_dim) for x in nested]


def build_eval_args(
    model_name,
    patch_size,
    tubelet_size,
    num_frames,
    logging_folder,
    checkpoint,
    write_tag,
    eval_cfg_paths,
    uniform_power=False,
    use_sdpa=False,
    clip_duration=None,
    use_silu=False,
    wide_silu=True,
    tag=None,
):
    """
    Helper function to parse the pre-training configs to construct the
    evaluation configs, return as a list of eval configs.
    """
    import warnings

    if eval_cfg_paths is None:
        logger.info("No evaluations specified!")
        return

    eval_nodes = None
    eval_tasks_per_node = None
    args_eval = []
    for i, f in enumerate(eval_cfg_paths):
        with open(f, "r") as y_file:
            _args = yaml.load(y_file, Loader=yaml.FullLoader)
            _tag = _args.get("tag", "")
            _args["tag"] = f"{tag}-{_tag}"
            _nodes = _args.get("nodes", None)
            _tasks = _args.get("tasks_per_node", 8)
            eval_nodes = _nodes if eval_nodes is None else eval_nodes
            eval_tasks_per_node = (
                _tasks if eval_tasks_per_node is None else eval_tasks_per_node
            )
            if (eval_nodes != _nodes) or (eval_tasks_per_node != _tasks):
                warnings.warn(
                    "Configs for online evals must use same number of nodes for slurm-batch processing"
                )

            _args["pretrain"] = {}
            _args["pretrain"]["model_name"] = model_name
            _args["pretrain"]["patch_size"] = patch_size
            _args["pretrain"]["tubelet_size"] = tubelet_size
            _args["pretrain"]["uniform_power"] = uniform_power
            _args["pretrain"]["use_sdpa"] = use_sdpa
            _args["pretrain"]["clip_duration"] = clip_duration
            _args["pretrain"]["use_silu"] = use_silu
            _args["pretrain"]["wide_silu"] = wide_silu
            _args["pretrain"]["frames_per_clip"] = num_frames
            _args["pretrain"]["folder"] = logging_folder
            _args["pretrain"]["checkpoint"] = checkpoint
            _args["pretrain"]["write_tag"] = write_tag

            args_eval += [_args]

    return eval_nodes, eval_tasks_per_node, args_eval


def load_checkpoint(
    r_path,
    encoder,
    predictor,
    target_encoder,
    opt,
    scaler,
    is_anneal=False,
    clip_sampling=None,
    predictor_conditioning=None,
    accept_new_labels=False,
    clip_lengths=None,
):
    """Resume training from a checkpoint of this trainer: model weights, optimizer and scaler
    state, and the epoch (0 when a cooldown starts from `anneal_ckpt`). Also returns the
    wandb run id the checkpoint was logged under (`None` if it has none).

    Everything must match the run exactly. Upstream skipped missing tensors, kept the current
    weights for mis-shaped ones and started a fresh optimizer when its groups did not match,
    which silently turned a resume into a partial re-initialisation.

    With `clip_sampling` (this run's `frame_sampling.sampling_record`), a resume of a checkpoint trained with
    other clip-sampling settings is refused (`frame_sampling.check_resume`). A cooldown starting from
    `anneal_ckpt` (`is_anneal`) is a new phase, not a resume, and is not checked.

    `predictor_conditioning` is this run's `clip_conditioning.checkpoint_record` (None: the option is off). A
    resume AND a cooldown are refused when the checkpoint's conditioning differs (`clip_conditioning.check_resume`;
    another labels table only with `accept_new_labels`): the predictor and the meaning of its ids stay those of the
    run. `clip_lengths` (`clip_lengths_record`) is checked the same way (`check_clip_lengths`).
    """
    logger.info(f"Loading {r_path}")
    checkpoint = robust_checkpoint_loader(r_path, map_location=torch.device("cpu"), weights_only=True)
    if clip_sampling is not None and not is_anneal:
        frame_sampling.check_resume(checkpoint, clip_sampling, r_path)
    clip_conditioning.check_resume(checkpoint, predictor_conditioning, r_path, accept_new_labels=accept_new_labels)
    check_clip_lengths(checkpoint, clip_lengths, r_path)
    needed = ["encoder", "predictor", "opt", "scaler"]
    needed += [] if target_encoder is None else ["target_encoder"]
    needed += [] if is_anneal else ["epoch"]
    missing = [k for k in needed if k not in checkpoint]
    if missing:
        raise KeyError(
            f"{r_path} is not a training checkpoint of this trainer: it has no {missing}. "
            "To start from another run's weights only, use `meta.init_checkpoint`."
        )
    epoch = 0 if is_anneal else checkpoint["epoch"]

    for name, model in (("encoder", encoder), ("predictor", predictor), ("target_encoder", target_encoder)):
        if model is None:
            continue
        try:
            model.load_state_dict(checkpoint[name], strict=True)
        except RuntimeError as e:
            raise RuntimeError(f"{r_path}: `{name}` does not match the {name} of this run.") from e
        logger.info(f"Loaded {name} from epoch {checkpoint.get('epoch')}, strict.")

    try:
        opt.load_state_dict(checkpoint["opt"])
    except ValueError as e:
        raise ValueError(f"{r_path}: the optimizer state does not match this run's parameter groups.") from e
    if (scaler is None) != (checkpoint["scaler"] is None):
        raise ValueError(
            f"{r_path} was saved {'without' if checkpoint['scaler'] is None else 'with'} a gradient scaler "
            f"and this run uses {'none' if scaler is None else 'one'}; check `meta.dtype`."
        )
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    logger.info(f"Loaded optimizer and scaler state; resuming at epoch {epoch}.")
    wandb_run_id = checkpoint.get("wandb_run_id")
    del checkpoint

    return (
        encoder,
        predictor,
        target_encoder,
        opt,
        scaler,
        epoch,
        wandb_run_id,
    )


def _load_matching_shapes(model, state, name):
    """Load the tensors whose name and shape match; keep the model's fresh initialization for the rest."""
    own = model.state_dict()
    matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    fresh = sorted(k for k in own if k not in matched)
    unused = sorted(k for k in state if k not in matched)
    model.load_state_dict(matched, strict=False)
    logger.info(f"Loaded {len(matched)}/{len(own)} {name} tensors by name and shape; "
                f"freshly initialized: {fresh}; checkpoint tensors not used: {unused}.")
    if not matched:
        raise RuntimeError(f"No {name} tensor matched the checkpoint.")


# Checkpoints of a run with several distinct clip lengths hold their order (`clip_lengths_record`) under this key:
# a clip length's position in it is its predictor mask token.
CLIP_LENGTHS_KEY = "clip_lengths"


def clip_lengths_record(dataset_fpcs):
    """The distinct clip lengths of `dataset_fpcs` in order (the mask-token order), or None with a single length
    (nothing to record: every checkpoint written before the record holds one)."""
    order = [int(f) for f in dict.fromkeys(dataset_fpcs)]
    return order if len(order) > 1 else None


def check_clip_lengths(checkpoint, current, path="the checkpoint"):
    """Refuse a checkpoint (resume, cooldown or `init_checkpoint`) whose distinct clip lengths are in another order
    than this run's (`current`, from `clip_lengths_record`): its predictor mask tokens would be swapped silently. A
    checkpoint without the record was written by a single-length run, or before the record existed: it loads as
    before (with a warning when this run has several lengths)."""
    saved = checkpoint.get(CLIP_LENGTHS_KEY)
    if saved is None:
        if current is not None:
            logger.warning(f"{path} records no clip-length order; this run's mask tokens follow {current}.")
        return
    if list(saved) != (current or []):
        raise ValueError(f"{path} was trained with the clip lengths {list(saved)} (mask tokens in this order) and this "
                         f"run has {current or 'one clip length'}: keep the order of `data.dataset_fpcs`.")


def predictor_conditioning_kwargs(cfg):
    """`init_video_model` arguments for `model.predictor_conditioning` (`cfg`): None or absent is off (no
    embedding); any other value must be a valid section (`clip_conditioning.from_config`, which refuses `{}` and
    `false`). Only the model's shape: the labels table is not read."""
    on = clip_conditioning.from_config(cfg) is not None
    return {"num_view_classes": clip_conditioning.NUM_VIEWS if on else 0,
            "num_acquisition_classes": clip_conditioning.NUM_ACQUISITIONS if on else 0,
            "num_kind_classes": clip_conditioning.NUM_KINDS if on else 0}


def predictor_conditioning_keys(predictor):
    """The state_dict keys of a predictor's conditioning embeddings (`model.predictor_conditioning`); empty without
    the option."""
    return [k for k in predictor.state_dict() if k.split(".")[-1] in ("view_embed", "acquisition_embed",
                                                                        "kind_embed")]


def load_pretrained_weights(r_path, encoder, predictor, target_encoder, encoder_key="encoder",
                            partial_predictor=False, partial_encoder=False, fresh_predictor_conditioning=False,
                            clip_lengths=None):
    """Initialize model weights from another run. Loads encoder, predictor, and
    target encoder weights strictly while keeping the optimizer and schedule fresh.
    Call before wrapping models in DDP.

    Args:
        r_path: path to the source checkpoint.
        encoder_key: checkpoint entry that seeds the online encoder (`encoder`, or the EMA
            entry so that student and teacher start from the same released weights).
        partial_predictor: load only the predictor tensors whose shapes match. Needed when the
            source predictor was trained for another target (e.g. Meta's ViT-L distilled from
            ViT-G predicts 1664-d ViT-G features, while deep self-supervision needs 4 x 1024).
        fresh_predictor_conditioning: this run's predictor has conditioning embeddings
            (`model.predictor_conditioning`) and the source predictor has none: load every other
            predictor tensor strictly and keep the embeddings at their (zero) start. Must be asked
            for (`meta.init_predictor_conditioning_fresh`); without it such a source is refused.
        clip_lengths: this run's `clip_lengths_record`; a source recording another order is refused.
    """
    logger.info(f"Initialising weights from {r_path}")
    # Load the checkpoint into CPU memory first rather than immediately putting everything
    # onto the GPU, which is safer (avoid suddenly allocating GPU memory while loading).
    checkpoint = robust_checkpoint_loader(r_path, map_location=torch.device("cpu"), weights_only=True)
    check_clip_lengths(checkpoint, clip_lengths, r_path)
    ema_key = "target_encoder" if "target_encoder" in checkpoint else "ema_encoder"
    if encoder_key == "ema":
        encoder_key = ema_key
    for name, key, model in (
        ("encoder", encoder_key, encoder),
        ("predictor", "predictor", predictor),
        ("target_encoder", ema_key, target_encoder),
    ):
        if key not in checkpoint:
            raise KeyError(
                f"{r_path} has no `{key}` weights for the {name}; "
                f"its entries are {sorted(checkpoint)}."
            )
        # Remove the `module.` prefix from DDP-wrapped model.
        state = {k.removeprefix("module."): v for k, v in checkpoint[key].items()}
        if name == "predictor" and partial_predictor:
            _load_matching_shapes(model, state, name)
            continue
        conditioning = predictor_conditioning_keys(model) if name == "predictor" else []
        if conditioning and not any(k in state for k in conditioning):
            if not fresh_predictor_conditioning:
                raise RuntimeError(
                    f"{r_path}: its predictor has no view/acquisition embeddings and this run's predictor has them "
                    "(model.predictor_conditioning). Set meta.init_predictor_conditioning_fresh: true to load every "
                    "other predictor tensor and start the embeddings at zero.")
            if set(state) != set(model.state_dict()) - set(conditioning):
                raise RuntimeError(f"{r_path}: `{key}` does not match the predictor built from this config "
                                   "(other than its conditioning embeddings).")
            model.load_state_dict(state, strict=False)  # shapes are still checked
            logger.info(f"Loaded predictor from `{key}`, strict except the conditioning embeddings "
                        f"{conditioning}, which start at zero.")
            continue
        if name != "predictor" and partial_encoder:
            _load_encoder_from_v2(model, state, name)
            continue
        try:
            # `strict=True`: the source checkpoint and the destination model must match exactly.
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                f"{r_path}: `{key}` does not match the {name} built from this config; "
                "check `model_name`, `pred_depth`, `pred_embed_dim` and `n_output_distillation`."
            ) from e
        logger.info(f"Loaded {name} from `{key}` (source epoch {checkpoint.get('epoch')}), strict.")
    logger.info("Weights only: optimizer, scaler, schedules and epoch start fresh.")
    del checkpoint


def _load_encoder_from_v2(model, state, name):
    """Load a V-JEPA 2.0-recipe encoder (EchoJEPA) into a V-JEPA 2.1 encoder (see
    `load_pretrained_weights(partial_encoder=True)`)."""
    own = model.state_dict()
    levels = sorted({k.split(".")[2] for k in own if k.startswith("backbone.norms_block.")}, key=int)
    remap = {}
    for k, v in state.items():
        if k.startswith("backbone.norm.") and levels:
            remap[k.replace("backbone.norm.", f"backbone.norms_block.{levels[-1]}.")] = v
        else:
            remap[k] = v
    matched = {k: v for k, v in remap.items() if k in own and own[k].shape == v.shape}
    required = [k for k in own if k.startswith(("backbone.blocks.", "backbone.patch_embed."))]
    missing_required = [k for k in required if k not in matched]
    if missing_required:
        raise RuntimeError(f"{name}: 2.0 checkpoint is missing required tensors {missing_required[:10]}.")
    unused = sorted(k for k in remap if k not in matched)
    if unused:
        raise RuntimeError(f"{name}: checkpoint tensors with no destination {unused[:10]}.")
    model.load_state_dict(matched, strict=False)
    fresh = sorted(k for k in own if k not in matched)
    logger.info(f"Loaded {len(matched)}/{len(own)} {name} tensors from a 2.0-recipe encoder; fresh: {fresh}.")


def load_frozen_teacher(r_path, model, encoder_key="ema"):
    """Frozen distillation teacher built from its own model config (may differ from the online
    encoder, e.g. Meta's V-JEPA 2.1 teaching an EchoJEPA student); loaded strictly."""
    return load_frozen_anchor(r_path, model, encoder_key=encoder_key)


def load_frozen_anchor(r_path, model, encoder_key="ema"):
    """Load the released encoder into `model` and freeze it, as a fixed anchor for continued
    pretraining (the online encoder is pulled towards its features so it cannot drift into a
    collapsed solution). Loaded from `r_path` itself, so it is the same on a fresh start and on
    a resume (where the online encoder comes from `latest.pth.tar`)."""
    checkpoint = robust_checkpoint_loader(r_path, map_location=torch.device("cpu"), weights_only=True)
    if encoder_key == "ema":
        encoder_key = "target_encoder" if "target_encoder" in checkpoint else "ema_encoder"
    state = {k.removeprefix("module."): v for k, v in checkpoint[encoder_key].items()}
    model.load_state_dict(state, strict=True)
    del checkpoint
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    logger.info(f"Frozen anchor encoder loaded from `{encoder_key}` of {r_path}, strict.")
    return model


class AnchorProjector(torch.nn.Module):
    """One Linear(embed_dim, embed_dim) per output level, mapping the student's layer-normed tokens
    [..., levels, embed_dim] into the frozen teacher's feature space. A single forward call per step,
    so it can be wrapped in DistributedDataParallel (multi-GPU gradient averaging)."""

    def __init__(self, levels, embed_dim):
        super().__init__()
        self.proj = torch.nn.ModuleList([torch.nn.Linear(embed_dim, embed_dim) for _ in range(levels)])

    def forward(self, x):
        if x.size(-2) != len(self.proj):
            raise ValueError(f"AnchorProjector has {len(self.proj)} levels, input has {x.size(-2)}.")
        return torch.stack([p(x[..., k, :]) for k, p in enumerate(self.proj)], dim=-2)


def anchor_loss(z, a, embed_dim, valid=None, proj=None):
    """Feature-distillation anchor: mean (1 - cosine) between the online encoder's context
    tokens `z` and the frozen anchor's tokens `a` for the same visible tokens, per output level
    (each level layer-normed, as the JEPA targets). Same nesting as the encoder output
    (list per clip length of list per mask of [B, N, levels * embed_dim]).

    `valid`: matching token-validity weights ([B, N, 1], same nesting) or None (every token counts).
    `proj`: optional `AnchorProjector` (or its DDP wrapper), applied to the student's layer-normed
    tokens [B, N, levels, embed_dim] before the cosine (needed when the teacher is another model).
    """
    loss, n = 0.0, 0
    for i, (zi, ai) in enumerate(zip(z, a)):
        for j, (zij, aij) in enumerate(zip(zi, ai)):
            levels = zij.size(-1) // embed_dim
            zl = F.layer_norm(zij.float().unflatten(-1, (levels, embed_dim)), (embed_dim,))
            if proj is not None:  # learned student->teacher map (teacher in another feature space)
                zl = proj(zl)
            al = F.layer_norm(aij.float().unflatten(-1, (levels, embed_dim)), (embed_dim,))
            dist = 1.0 - F.cosine_similarity(zl, al, dim=-1)  # [B, N, levels]
            if valid is None:
                loss = loss + dist.mean()
            else:
                w = valid[i][j].float()  # [B, N, 1]
                loss = loss + (dist * w).sum() / (w.sum() * levels).clamp(min=1)
            n += 1
    return loss / max(n, 1)


def anchor_weight(step, weight, final_weight, start_iter, total_iters):
    """Anchor weight: 0 before `start_iter` (encoder frozen, nothing to anchor), then linear
    decay from `weight` at `start_iter` to `final_weight` at `total_iters`, held after."""
    if weight <= 0 or step < start_iter:
        return 0.0
    t = min(1.0, (step - start_iter) / max(1, total_iters - start_iter))
    return float(weight + t * (final_weight - weight))


def select_load_path(latest_path, load_model, r_file, is_anneal, resume_anneal, anneal_ckpt):
    """Select the checkpoint to load. Annealing always loads a checkpoint; normal training may
    start fresh.

    Returns:
        (checkpoint_path, resumed_anneal)
    """
    # If it's a cooldown run, it must load something because a cooldown run is never allowed to
    # start from random weights.
    if is_anneal:
        # A cooldown loads `anneal_ckpt` or its own latest checkpoint; a named file would be ignored.
        if r_file is not None:
            raise ValueError(
                "A cooldown starts from `optimization.anneal_ckpt` or resumes its own latest.pth.tar; "
                "remove `meta.read_checkpoint`."
            )
        # If the cooldown started previously, continue the cooldown from where it stopped.
        if resume_anneal and os.path.exists(latest_path):
            return latest_path, True
        # Otherwise, start from checkpoint `anneal_ckpt` (starting point of cooldown training).
        if not os.path.exists(anneal_ckpt):
            raise FileNotFoundError(f"Cooldown needs `anneal_ckpt`, not found: {anneal_ckpt}.")
        return anneal_ckpt, False
    # Otherwise, this is a normal training run.
    # A named checkpoint is a resume, so it needs `load_checkpoint`; upstream silently ignored it.
    if r_file is not None and not load_model:
        raise ValueError(
            f"`meta.read_checkpoint` ({r_file}) needs `meta.load_checkpoint: true`; "
            "set it to resume from that file, or remove `meta.read_checkpoint`."
        )
    # Start using its normal fresh initialization if `load_model=False`.
    if not load_model:
        return None, resume_anneal
    # Load the checkpoint otherwise.
    if r_file is not None:
        if not os.path.exists(r_file):
            raise FileNotFoundError(f"`read_checkpoint` not found: {r_file}.")
        return r_file, resume_anneal
    return (latest_path if os.path.exists(latest_path) else None), resume_anneal


def token_validity(clip_indices, tubelet_size, grid_size):
    """Return 1.0 for tokens containing real frames and 0.0 for pure padding.

    Padding frames use clip index `-1`. A tubelet is valid if it contains at
    least one real frame.

    Args:
        clip_indices: frame indices [B, T], with `-1` for padding.

    Returns:
        Validity mask [B, T' * grid_size**2, 1].
    """
    # Change indices into Boolean mask: mask out padded frames (`-1`).
    real = clip_indices >= 0
    B, T = real.shape
    if T % tubelet_size:
        raise ValueError(
            f"Clips of {T} frames do not split into tubelets of {tubelet_size}; "
            "every `data.dataset_fpcs` entry must be a multiple of `data.tubelet_size`."
        )
    # Keep tubelets that contain at least one real frame.
    real = real.view(B, T // tubelet_size, tubelet_size).any(dim=2)
    return real.repeat_interleave(grid_size * grid_size, dim=1).unsqueeze(-1).float()


def masked_l1_loss(z, h, loss_exp, valid=None, d_weights=None):
    """Calculate the actual prediction loss between the predictor's prediction and the
    target encoder's target: mean |z - h|^p / p over valid tokens. Optionally ignores
    padded tokens and applies inverse distance weighting.

    Args:
        z, h: prediction and target embeddings [B, K, D].
        valid: optional token-validity mask [B, K, 1].
        d_weights: optional distance weights [B, K].

    Returns:
        Scalar prediction loss.
    """
    err = torch.abs(z - h) ** loss_exp
    if d_weights is not None:
        err = err * (1 / d_weights.unsqueeze(2))
    if valid is None:
        return torch.mean(err) / loss_exp
    n = (valid.sum() * err.size(-1)).clamp(min=1)
    return (err * valid).sum() / n / loss_exp


def feature_spread(features, valid=None):
    """Measure how different the target encoder's clips are from each other, to detect the
    representation collapse that a falling loss can hide (features that barely differ are
    easy to predict).

    Args:
        features: target features [B, N, D], or a list of them (one per clip length).
        valid: matching token-validity masks [B, N, 1], or None to pool every token.

    Returns:
        (clip_cosine, effective_rank) as floats; `NaN` when there are fewer than two clips.
    """
    # Normalize input into a list.
    if isinstance(features, torch.Tensor):
        features, valid = [features], [valid]
    if valid is None:
        valid = [None] * len(features)
    
    # Each clip is mean-pooled over its valid tokens.
    pooled = []
    with torch.no_grad():
        # Padded tokens are excluded.
        for h, v in zip(features, valid):
            h = h.detach().float()
            if v is None:
                pooled.append(h.mean(dim=1))
            else:
                v = v.detach().float()
                pooled.append((h * v).sum(dim=1) / v.sum(dim=1).clamp(min=1))
        # Values (clip cos & effective rank) depend on the number of clips, so compare
        # runs with the same batch size.
        pooled = torch.cat(pooled)
        n = pooled.size(0)
        if n < 2:
            return float("nan"), float("nan")
        # Clip cosine: mean cosine similarity between different clips; it rises towards `1`
        # as every clip maps to the same features.
        unit = F.normalize(pooled, dim=1)
        sim = unit @ unit.T
        clip_cosine = (sim.sum() - sim.diagonal().sum()) / (n * (n - 1))
        # Effective rank: measures the number of meaningful independent directions the
        # clip features span; exp of the entropy of the singular values of the centered
        # pooled features. Ranges from 0 (all clips identical) to at most `num_clips - 1`.
        s = torch.linalg.svdvals(pooled - pooled.mean(dim=0, keepdim=True))
        if s.sum() <= 1e-6 * pooled.norm():
            return float(clip_cosine), 0.0
        p = s / s.sum()
        p = p[p > 0]
        effective_rank = torch.exp(-(p * p.log()).sum())
    return float(clip_cosine), float(effective_rank)


# `loss.group_weighting`: how the loss terms of the clip-length groups of a batch (one group per distinct
# `dataset_fpcs` entry present) are combined. `equal` (upstream, the default): every (group, mask) term counts the
# same, whatever the group's size. `samples`: each group weighs its share of the batch's clips.
GROUP_WEIGHTINGS = ("equal", "samples")


def validate_group_weighting(value):
    """Return `value` if it is a `loss.group_weighting` mode, else raise."""
    if value not in GROUP_WEIGHTINGS:
        raise ValueError(f"loss.group_weighting must be one of {GROUP_WEIGHTINGS}, got {value!r}.")
    return value


def clip_group_weights(group_sizes, mode):
    """The weight of each clip-length group in the loss, or None for upstream's equal (group, mask) average. None as
    well with a single group, where both modes are the same loss: the upstream code path then runs unchanged.
    `samples`: group i weighs (clips in group i) / (clips in the batch)."""
    if validate_group_weighting(mode) == "equal" or len(group_sizes) < 2:
        return None
    total = float(sum(group_sizes))
    return [n / total for n in group_sizes]


def level_losses(z, h, masks, valid, embed_dim, loss_exp, group_weights=None):
    """Prediction loss of each distilled encoder level, for the logs only.

    `z` and `h` hold the levels side by side along the last axis (`embed_dim` each, the
    deepest last). The masks and padding weights are applied as in the training loss, so
    the mean of the returned values equals that loss.

    Args:
        z: predictions, [clip length][mask] -> [B, K, L * embed_dim].
        h: normalized targets, [clip length] -> [B, N, L * embed_dim].
        masks: indices of the predicted tokens, [clip length][mask] -> [B, K].
        valid: token-validity masks, [clip length] -> [B, N, 1].

        group_weights: optional weight of each clip length (`clip_group_weights`), as in the training loss.

    Returns:
        A list of L floats, shallowest level first.
    """
    with torch.no_grad():
        totals, n = None, 0
        for i, (zi, hi, mi, vi) in enumerate(zip(z, h, masks, valid)):
            hm = apply_masks(hi, mi, concat=False)
            vm = apply_masks(vi, mi, concat=False)
            for zij, hij, vij in zip(zi, hm, vm):
                terms = torch.stack([
                    masked_l1_loss(zl.float(), hl.float(), loss_exp, valid=vij)
                    for zl, hl in zip(zij.split(embed_dim, dim=-1), hij.split(embed_dim, dim=-1))
                ])
                if group_weights is not None:  # the group's weight, shared by its masks
                    terms = terms * (group_weights[i] / len(zi))
                totals = terms if totals is None else totals + terms
                n += 1
        if group_weights is not None:
            return [float(t) for t in totals]
        return [float(t) for t in totals / max(n, 1)]


def _std_over_rows(x):
    """Mean over feature dimensions of the standard deviation over rows of x [R, D]."""
    if x.size(0) < 2:
        return float("nan")
    return float(x.float().std(dim=0).mean())


def teacher_student_diagnostics(z, h, masks, valid, embed_dim, loss_exp, group_weights=None):
    """Cheap per-step checks of the target (teacher) features and the predictions, for the logs only.

    Returns a dict of floats:
      - `clip_cosine_last`, `effective_rank_last`: `feature_spread` of the deepest level alone,
        so runs with 1 and 4 distilled levels can be compared on the same features.
      - `target_token_std`: spread of the deepest target level across the real tokens of a
        clip, averaged over clips. It falls towards 0 when every token of a clip gets the same
        features (a collapse that `clip_cosine` cannot see, since clips may still differ).
      - `pred_target_std_ratio`: spread of the predictions over the predicted tokens divided
        by the spread of their targets. Well below 1 means the predictor outputs the mean.
      - `loss_pred_level{i}`: prediction loss of each level (see `level_losses`), when there is
        more than one level.
    """
    with torch.no_grad():
        n_levels = h[0].size(-1) // embed_dim
        last = [hi[..., -embed_dim:] for hi in h]
        clip_cosine_last, effective_rank_last = feature_spread(last, valid)

        token_stds = []
        for hi, vi in zip(last, valid):
            for b in range(hi.size(0)):
                real = vi[b, :, 0] > 0
                if int(real.sum()) > 1:
                    token_stds.append(_std_over_rows(hi[b][real]))
        target_token_std = sum(token_stds) / len(token_stds) if token_stds else float("nan")

        preds, targets = [], []
        for zi, hi, mi, vi in zip(z, h, masks, valid):
            hm = apply_masks(hi, mi, concat=False)
            vm = apply_masks(vi, mi, concat=False)
            for zij, hij, vij in zip(zi, hm, vm):
                real = vij[..., 0] > 0
                preds.append(zij[..., -embed_dim:][real])
                targets.append(hij[..., -embed_dim:][real])
        pred_std, target_std = _std_over_rows(torch.cat(preds)), _std_over_rows(torch.cat(targets))
        ratio = pred_std / target_std if target_std > 0 else float("nan")

        out = {
            "clip_cosine_last": clip_cosine_last,
            "effective_rank_last": effective_rank_last,
            "target_token_std": target_token_std,
            "pred_target_std_ratio": ratio,
        }
        if n_levels > 1:
            for i, value in enumerate(level_losses(z, h, masks, valid, embed_dim, loss_exp, group_weights)):
                out[f"loss_pred_level{i}"] = value
        return out


def relative_param_distance(student_params, teacher_params):
    """||student - teacher|| / ||teacher|| over all parameters: how far the EMA target encoder
    lags behind the trained encoder. Near 0 for a fresh copy; a sudden rise means the
    student moves faster than the EMA can follow."""
    with torch.no_grad():
        diff, ref = 0.0, 0.0
        for q, k in zip(student_params, teacher_params):
            diff = diff + (q.detach().float() - k.detach().float()).pow(2).sum()
            ref = ref + k.detach().float().pow(2).sum()
        ref = float(ref)
        return float(diff) ** 0.5 / ref ** 0.5 if ref > 0 else float("nan")


class CollapseGuard:
    """Stops a run whose target features have collapsed, judged on the all-rank means of
    `feature_spread` of the deepest target level that the trainer computes at each logging
    step ("a check").

    Defaults shipped in the retrain configs, set from the feature statistics of earlier archive
    pretraining runs (global batch 256, 64 clips per GPU, 1 level): a random-init encoder starts
    near collapse (clip cosine close to 1, effective rank near its random-init level) and leaves
    that phase during warmup. Hence `start_step` 6000, `max_clip_cosine` 0.9,
    `min_effective_rank` 16 (about the random-init level), `min_rank_frac_of_peak` 0.5 and
    `patience` 50 checks (500 steps at one check per 10 steps). Replayed over those runs, these
    limits never trip; without `start_step` they trip during the random-init phase.

    A check is bad when, from `start_step` on, any set limit is crossed:
      - `max_clip_cosine`: clips look alike (mean cosine between different clips above it);
      - `min_effective_rank`: too few directions in use (effective rank below it);
      - `min_rank_frac_of_peak`: effective rank fell below this fraction of the highest value
        seen since `start_step` in this job (a restart starts a new peak).
    The guard trips after `patience` consecutive bad checks; any good check resets the count.
    Checks with a non-finite metric neither count nor reset (non-finite losses already stop
    the run). After `warn_after` consecutive bad checks (default patience // 5, at least 1) it
    raises a warning once per bad streak (`pop_warning`), which the trainer sends as a W&B alert.

    Both metrics depend on the number of clips per GPU (effective rank is at most
    clips - 1), so absolute limits must be set for the configured batch size.
    """

    KEYS = ("enabled", "start_step", "max_clip_cosine", "min_effective_rank", "min_rank_frac_of_peak", "patience",
            "warn_after")

    def __init__(self, start_step=0, max_clip_cosine=None, min_effective_rank=None,
                 min_rank_frac_of_peak=None, patience=1, warn_after=None):
        if max_clip_cosine is None and min_effective_rank is None and min_rank_frac_of_peak is None:
            raise ValueError("collapse_guard needs at least one of max_clip_cosine, min_effective_rank "
                             "and min_rank_frac_of_peak.")
        if int(patience) < 1:
            raise ValueError(f"collapse_guard.patience must be at least 1, got {patience!r}.")
        if int(start_step) < 0:
            raise ValueError(f"collapse_guard.start_step must be 0 or more, got {start_step!r}.")
        if max_clip_cosine is not None and not -1.0 < float(max_clip_cosine) < 1.0:
            raise ValueError(f"collapse_guard.max_clip_cosine must lie in (-1, 1), got {max_clip_cosine!r}.")
        if min_effective_rank is not None and not float(min_effective_rank) > 0:
            raise ValueError(f"collapse_guard.min_effective_rank must be positive, got {min_effective_rank!r}.")
        if min_rank_frac_of_peak is not None and not 0.0 < float(min_rank_frac_of_peak) < 1.0:
            raise ValueError(
                f"collapse_guard.min_rank_frac_of_peak must lie in (0, 1), got {min_rank_frac_of_peak!r}.")
        self.start_step = int(start_step)
        self.max_clip_cosine = None if max_clip_cosine is None else float(max_clip_cosine)
        self.min_effective_rank = None if min_effective_rank is None else float(min_effective_rank)
        self.min_rank_frac_of_peak = None if min_rank_frac_of_peak is None else float(min_rank_frac_of_peak)
        self.patience = int(patience)
        self.warn_after = max(1, self.patience // 5) if warn_after is None else int(warn_after)
        if not 1 <= self.warn_after <= self.patience:
            raise ValueError(f"collapse_guard.warn_after must lie in [1, patience], got {warn_after!r}.")
        self.pending_warning = None
        self.bad_checks = 0
        self.peak_rank = float("nan")
        self.first_bad_step = None

    @classmethod
    def from_config(cls, cfg):
        """The guard a `diagnostics.collapse_guard` section describes; None when absent or disabled."""
        if not cfg:
            return None
        unknown = set(cfg) - set(cls.KEYS)
        if unknown:
            raise ValueError(f"Unknown collapse_guard keys {sorted(unknown)}; expected some of {list(cls.KEYS)}.")
        if not cfg.get("enabled", False):
            return None
        return cls(**{k: v for k, v in cfg.items() if k != "enabled"})

    def thresholds(self):
        return {
            "start_step": self.start_step,
            "max_clip_cosine": self.max_clip_cosine,
            "min_effective_rank": self.min_effective_rank,
            "min_rank_frac_of_peak": self.min_rank_frac_of_peak,
            "patience": self.patience,
            "warn_after": self.warn_after,
        }

    def _violations(self, clip_cosine, effective_rank):
        found = []
        if self.max_clip_cosine is not None and clip_cosine > self.max_clip_cosine:
            found.append(f"clip_cosine {clip_cosine:.4f} > {self.max_clip_cosine}")
        if self.min_effective_rank is not None and effective_rank < self.min_effective_rank:
            found.append(f"effective_rank {effective_rank:.2f} < {self.min_effective_rank}")
        if self.min_rank_frac_of_peak is not None and math.isfinite(self.peak_rank):
            floor = self.min_rank_frac_of_peak * self.peak_rank
            if effective_rank < floor:
                found.append(
                    f"effective_rank {effective_rank:.2f} < {self.min_rank_frac_of_peak} x peak "
                    f"{self.peak_rank:.2f} = {floor:.2f}")
        return found

    def pop_warning(self):
        """The warning raised by the last checks, once; None when there is none."""
        warning, self.pending_warning = self.pending_warning, None
        return warning

    def update(self, step, clip_cosine, effective_rank):
        """Record one check. Returns the reason to stop, or None to continue."""
        if step < self.start_step:
            return None
        if not (math.isfinite(clip_cosine) and math.isfinite(effective_rank)):
            return None
        violations = self._violations(clip_cosine, effective_rank)
        # The peak is updated after the check, so a fall is measured against earlier checks only.
        self.peak_rank = effective_rank if not math.isfinite(self.peak_rank) else max(self.peak_rank, effective_rank)
        if not violations:
            self.bad_checks, self.first_bad_step = 0, None
            return None
        self.bad_checks += 1
        if self.first_bad_step is None:
            self.first_bad_step = step
        if self.bad_checks == self.warn_after and self.bad_checks < self.patience:
            self.pending_warning = (
                f"{self.bad_checks} consecutive bad checks from step {self.first_bad_step} to step {step} "
                f"(the run stops at {self.patience}); last check: " + "; ".join(violations)
            )
        if self.bad_checks < self.patience:
            return None
        return (
            f"representation collapse: {self.bad_checks} consecutive bad checks from step "
            f"{self.first_bad_step} to step {step}; last check: " + "; ".join(violations)
        )


def git_state(repo_dir):
    """(commit, dirty) of the checkout holding this code; ("unknown", None) without git."""
    import subprocess

    try:
        commit = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=30, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=60, check=True).stdout
        return commit, bool(status.strip())
    except Exception:
        return "unknown", None


def file_fingerprint(path):
    """Size, modification time and SHA-256 of a local file; `exists: False` when it is not one."""
    import hashlib

    if not (isinstance(path, str) and os.path.isfile(path)):
        return {"path": path, "exists": False}
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    stat = os.stat(path)
    return {"path": path, "exists": True, "bytes": stat.st_size, "mtime": int(stat.st_mtime),
            "sha256": digest.hexdigest()}


def colour_fix_setting():
    """The load-time legacy YBR colour fix as this process applies it (src/datasets/utils/color_order.py): the raw
    `ECHOJEPA_LEGACY_YBR_FIX` (None when unset, i.e. on), whether the fix is on, and the exception list it reads."""
    from src.datasets.utils import color_order

    exceptions = os.environ.get("ECHOJEPA_YBR_EXCEPTIONS", color_order.DEFAULT_EXCEPTIONS)
    return {"ECHOJEPA_LEGACY_YBR_FIX": os.environ.get("ECHOJEPA_LEGACY_YBR_FIX"),
            "enabled": color_order._enabled(), "exceptions": file_fingerprint(exceptions)}


def run_record(args, repo_dir):
    """What a training job ran: code commit, config checksum, the training manifests (paths and checksums), the
    colour-fix setting, the stills settings (`data.stills`: share, vendor allow-list, MANIFEST.json checksum), the
    clip sampling (`fps`, `fractional_frame_step`, `temporal_padding`, `dataset_fpcs`), the predictor conditioning
    (`model.predictor_conditioning`: vocabularies, drop probability, labels checksum; None when off), the loss
    weighting of the clip-length groups (`loss.group_weighting`) and,
    when the feature monitor is on, its clip and label files (paths and checksums). Kept on
    the training machine; never sent to W&B."""
    import datetime
    import hashlib
    import json

    commit, dirty = git_state(repo_dir)
    data = args.get("data") or {}
    meta = args.get("meta") or {}
    opt = args.get("optimization") or {}
    monitor = (args.get("diagnostics") or {}).get("monitor") or {}
    monitor_files = None
    if monitor and monitor.get("enabled", True):
        monitor_files = {k: file_fingerprint(monitor[k]) if monitor.get(k) else None for k in ("clips", "labels")}
    config_text = json.dumps(args, sort_keys=True, default=str)
    return {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "git_dirty": dirty,
        "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "manifests": [file_fingerprint(p) for p in data.get("datasets", [])],
        "monitor": monitor_files,
        # `data.stills`: share, vendor allow-list and the stills manifest's MANIFEST.json checksum (None without).
        "stills": stills_run_record_entry(data.get("stills")),
        # As the loader reads clips (stills are static clips: no frame rate applies to them).
        "clip_sampling": {**frame_sampling.sampling_record(data.get("fps"), data.get("fractional_frame_step", False)),
                          "temporal_padding": data.get("temporal_padding", "black"),
                          "dataset_fpcs": data.get("dataset_fpcs")},
        "predictor_conditioning": clip_conditioning.run_record_entry((args.get("model") or {}).get(
            "predictor_conditioning")),
        # How the clip-length groups of a batch share the loss (`loss.group_weighting`, default upstream's `equal`).
        "loss_group_weighting": (args.get("loss") or {}).get("group_weighting", "equal"),
        "colour_fix": colour_fix_setting(),
        "init_checkpoint": meta.get("init_checkpoint"),
        "anneal_ckpt": opt.get("anneal_ckpt") if opt.get("is_anneal") else None,
    }


def clip_grads_with_norm_(parameters, max_norm, total_norm):
    """Standard gradient clipping: scale gradients in place so their total norm does not
    exceed `max_norm` for one training step. Uses the precomputed `total_norm` to determine
    the scaling factor.
    """
    total_norm = torch.as_tensor(total_norm, dtype=torch.float32)
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    with torch.no_grad():
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(clip_coef.to(p.grad.device))


def init_video_model(
    device,
    patch_size=16,
    max_num_frames=16,
    tubelet_size=2,
    model_name="vit_base",
    crop_size=224,
    pred_depth=6,
    pred_num_heads=None,
    pred_embed_dim=384,
    uniform_power=False,
    use_mask_tokens=False,
    num_mask_tokens=2,
    zero_init_mask_tokens=True,
    use_sdpa=False,
    use_rope=False,
    use_silu=False,
    use_pred_silu=False,
    wide_silu=False,
    is_causal=False,
    pred_is_causal=False,
    use_activation_checkpointing=False,
    return_all_tokens=False,
    chop_last_n_tokens=0,
    init_type="default",
    img_temporal_dim_size=None,
    n_registers=0,
    n_registers_predictor=0,
    has_cls_first=False,
    interpolate_rope=False,
    modality_embedding=False,
    n_output_distillation=4,
    num_view_classes=0,
    num_acquisition_classes=0,
    num_kind_classes=0,
):
    encoder = video_vit.__dict__[model_name](
        img_size=crop_size,
        patch_size=patch_size,
        num_frames=max_num_frames,
        tubelet_size=tubelet_size,
        uniform_power=uniform_power,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        wide_silu=wide_silu,
        use_activation_checkpointing=use_activation_checkpointing,
        is_causal=is_causal,
        use_rope=use_rope,
        init_type=init_type,
        img_temporal_dim_size=img_temporal_dim_size,
        n_registers=n_registers,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        modality_embedding=modality_embedding,
        n_output_distillation=n_output_distillation,
    )
    encoder = MultiSeqWrapper(encoder)
    predictor = vit_pred.__dict__["vit_predictor"](
        img_size=crop_size,
        use_mask_tokens=use_mask_tokens,
        patch_size=patch_size,
        num_frames=max_num_frames,
        tubelet_size=tubelet_size,
        embed_dim=encoder.backbone.embed_dim,
        predictor_embed_dim=pred_embed_dim,
        depth=pred_depth,
        num_heads=(
            encoder.backbone.num_heads if pred_num_heads is None else pred_num_heads
        ),
        uniform_power=uniform_power,
        num_mask_tokens=num_mask_tokens,
        zero_init_mask_tokens=zero_init_mask_tokens,
        use_rope=use_rope,
        use_sdpa=use_sdpa,
        is_causal=pred_is_causal,
        use_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_activation_checkpointing=use_activation_checkpointing,
        return_all_tokens=return_all_tokens,
        chop_last_n_tokens=chop_last_n_tokens,
        n_registers=n_registers_predictor,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        modality_embedding=modality_embedding,
        img_temporal_dim_size=img_temporal_dim_size,
        n_output_distillation=n_output_distillation,
        # Predictor-only view / acquisition / kind embeddings (`model.predictor_conditioning`); 0: none, as before.
        num_view_classes=num_view_classes,
        num_acquisition_classes=num_acquisition_classes,
        num_kind_classes=num_kind_classes,
    )
    predictor = PredictorMultiSeqWrapper(predictor)

    encoder.to(device)
    predictor.to(device)
    logger.info(encoder)
    logger.info(predictor)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"Encoder number of parameters: {count_parameters(encoder)}")
    logger.info(f"Predictor number of parameters: {count_parameters(predictor)}")

    return encoder, predictor


def init_opt(
    is_anneal,
    encoder,
    predictor,
    iterations_per_epoch,
    start_lr,
    ref_lr,
    warmup,
    num_epochs,
    use_radamw=False,
    wd=1e-6,
    final_wd=1e-6,
    final_lr=0.0,
    mixed_precision=False,
    ipe_scale=1.25,
    betas=(0.9, 0.999),
    eps=1e-8,
    zero_init_bias_wd=True,
):
    param_groups = [
        {
            "params": (
                p
                for n, p in encoder.named_parameters()
                if ("bias" not in n) and (len(p.shape) != 1)
            )
        },
        {
            "params": (
                p
                for n, p in predictor.named_parameters()
                if ("bias" not in n) and (len(p.shape) != 1)
            )
        },
        {
            "params": (
                p
                for n, p in encoder.named_parameters()
                if ("bias" in n) or (len(p.shape) == 1)
            ),
            "WD_exclude": zero_init_bias_wd,
            "weight_decay": 0,
        },
        {
            "params": (
                p
                for n, p in predictor.named_parameters()
                if ("bias" in n) or (len(p.shape) == 1)
            ),
            "WD_exclude": zero_init_bias_wd,
            "weight_decay": 0,
        },
    ]

    if use_radamw:
        from src.utils.adamw import AdamW as RAdamW

        logger.info("Using Rescaled-AdamW")
        optimizer = RAdamW(param_groups, betas=betas, eps=eps)
    else:
        logger.info("Using AdamW")
        optimizer = torch.optim.AdamW(param_groups, betas=betas, eps=eps)

    if not is_anneal:
        scheduler = WarmupCosineSchedule(
            optimizer,
            warmup_steps=int(warmup * iterations_per_epoch),
            start_lr=start_lr,
            ref_lr=ref_lr,
            final_lr=final_lr,
            T_max=int(ipe_scale * num_epochs * iterations_per_epoch),
        )
    else:
        scheduler = LinearDecaySchedule(
            optimizer,
            ref_lr=ref_lr,
            final_lr=final_lr,
            T_max=int(ipe_scale * num_epochs * iterations_per_epoch),
        )
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=wd,
        final_wd=final_wd,
        T_max=int(ipe_scale * num_epochs * iterations_per_epoch),
    )

    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None
    return optimizer, scaler, scheduler, wd_scheduler
