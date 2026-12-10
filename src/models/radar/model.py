# src/models/radar/model.py

"""RADAR structure alignment as one module (the one DDP wraps): structure pooler, caption encoder and the
structure loss with its temperature. The momentum teacher stays outside, because it is never trained.

A (study, structure) row takes part when the study's bag has an eligible clip for the structure and the structure
has a training caption. Only those captions are encoded; when a rank has none, one padding caption is encoded with
zero weight. The dense caption tensor that the loss all-gathers always depends on the encoded captions (with zero
weight where no row is scattered), so on every rank, with or without captions, its gather takes part in backward
(the gather's backward is a collective) and backward reaches the same parameters (DDP needs it).

Doppler stills (optional): when the batch holds `still_tokens`, the pooler also reads the still stream, and with
measurement heads the loss adds `measurement_weight` times their loss (`src/models/radar/heads.py`). The structure
stats keep their v0 shape; the heads' stats are in `last_measurement` ({target: {"n", "loss"}}, or None).

Structure masks (optional): when the batch holds `clip_mask` / `clip_mask_valid`, they are passed to a pooler built
with `mask_prior` or `mask_tokens` (options 2 and 3), and with `mask_attention_weight` > 0 (option 1) the loss adds
that weight times `mask_attention_loss`: for each (study, structure) whose bag holds a clip with its mask, the KL
divergence from the mask's coverage to the structure's last-block attention, both restricted to those clips' tokens
and renormalised there. It shapes where the query looks inside the masked clips; how much it reads those clips
against its other keys is left to the caption loss. Its stats are in `last_mask` ({"rows", "kl", "inside"}, or None):
`inside` is the mean share of a row's whole attention that falls on tokens at least half covered by its mask.
"""

import torch
import torch.nn as nn

from src.models.radar.heads import measurement_loss

STILL_KEYS = ("still_tokens", "still_valid", "still_eligible", "still_type_ids", "still_cond", "still_bias")
MASK_KEYS = ("clip_mask", "clip_mask_valid")


def mask_attention_loss(attention, clip_mask, clip_mask_valid, eligible, clip_valid, eps=1e-6):
    """(loss, stats) of option 1. attention [B, S, C * L] (last block, head mean); clip_mask [B, C, L, S] coverage;
    clip_mask_valid [B, C, S]; eligible [B, S, C]; clip_valid [B, C]. The loss is the mean over the rows that have a
    usable mask of KL(target || attention), both restricted to the masked clips' tokens and renormalised there; with
    no such row it is zero but still depends on the attention (every DDP rank must reach the same parameters)."""
    B, C, L, S = clip_mask.shape
    attn = attention.float().reshape(B, S, C, L)
    cover = clip_mask.permute(0, 3, 1, 2).float()                                           # [B, S, C, L]
    usable = (clip_mask_valid.permute(0, 2, 1) & eligible & clip_valid[:, None, :]
              & (cover.sum(dim=-1) > 0))                                                     # [B, S, C]
    rows = usable.any(dim=-1)                                                                # [B, S]
    if not bool(rows.any()):
        return 0.0 * attention.sum(), {"rows": 0, "kl": None, "inside": None}
    m = usable[..., None].float()
    p = attn * m
    p_total = p.sum(dim=(2, 3))
    p = p / p_total.clamp_min(eps)[..., None, None]
    t = cover * m
    t = t / t.sum(dim=(2, 3)).clamp_min(eps)[..., None, None]
    kl = (t * (torch.log(t + eps) - torch.log(p + eps))).sum(dim=(2, 3))                   # [B, S]
    loss = kl[rows].mean()
    return loss, {"rows": int(rows.sum()), "kl": float(loss.detach()),
                  "inside": float((attn * (cover > 0.5) * m).sum(dim=(2, 3))[rows].mean().detach())}


class RadarModel(nn.Module):

    def __init__(self, pooler, text_encoder, loss, heads=None, measurement_weight=1.0, target_weights=None,
                 head_cond_index=None, mask_attention_weight=0.0):
        super().__init__()
        self.pooler = pooler
        self.text = text_encoder
        self.loss = loss
        self.heads = heads
        self.measurement_weight = float(measurement_weight)
        self.target_weights = target_weights
        # the head's side inputs among the still stream's conditioning columns (None: all of them)
        self.head_cond_index = None if head_cond_index is None else list(head_cond_index)
        self.last_measurement = None
        self.mask_attention_weight = float(mask_attention_weight)
        self.last_mask = None

    def forward(self, batch, teacher=None):
        """Returns (loss, per-structure stats, valid [B, S])."""
        extra = {k: batch.get(k) for k in STILL_KEYS} if "still_tokens" in batch else {}
        if "demo" in batch and getattr(self.pooler, "demo_film", None) is not None:
            extra["demo"] = batch["demo"]
        if "clip_mask" in batch:
            extra.update({k: batch[k] for k in MASK_KEYS})
        want_attention = self.mask_attention_weight > 0
        if want_attention and "clip_mask" not in batch:
            raise ValueError("mask_attention_weight needs clip masks in the batch (data.masks).")
        out = self.pooler(batch["tokens"], batch["clip_valid"], batch["eligible"], batch["view_ids"],
                          batch["acquisition_ids"], return_attention=want_attention, **extra)
        _, z, has_clip = out[:3]
        valid = has_clip & batch["has_caption"]
        b, s = valid.nonzero(as_tuple=True)
        ids, mask = batch["text_ids"], batch["text_mask"]
        if b.numel():
            rows_ids, rows_mask = ids[b, s], mask[b, s]
        else:
            rows_ids, rows_mask = ids[:1, 0], mask[:1, 0]
        t_rows = self.text(rows_ids, rows_mask)
        # Zero-weighted dependency inside the gathered tensor: without it a rank with no caption would gather a
        # constant, skip the gather's backward collective, and stall or break the other ranks' backward.
        t = t_rows.new_zeros(z.shape) + 0.0 * t_rows.sum()
        if b.numel():
            t = t.index_put((b, s), t_rows)
        teacher_dense = None
        if self.loss.use_abnormal_teacher:
            if teacher is None:
                raise ValueError("The loss uses abnormal teacher weights: pass the momentum teacher.")
            teacher_dense = torch.zeros(z.shape, dtype=torch.float32, device=z.device)
            if b.numel():
                teacher_dense[b, s] = teacher(rows_ids, rows_mask).float()
        loss, stats = self.loss(z, t, valid, batch["caption_ids"], batch["normal"], batch["abnormal"], teacher_dense)
        self.last_mask = None
        if want_attention:
            m_loss, self.last_mask = mask_attention_loss(out[3], batch["clip_mask"], batch["clip_mask_valid"],
                                                         batch["eligible"], batch["clip_valid"])
            loss = loss + self.mask_attention_weight * m_loss
        self.last_measurement = None
        if self.heads is not None:
            cond = batch.get("still_cond")
            if cond is not None and self.head_cond_index is not None:
                cond = cond[..., self.head_cond_index]
            pred = self.heads(batch["still_tokens"], cond,
                              batch.get("demo") if self.heads.film is not None else None)
            present = batch["still_y_mask"] & batch["still_valid"][..., None]
            m_loss, m_stats = measurement_loss(pred, batch["still_y"], present, self.target_weights)
            loss = loss + self.measurement_weight * m_loss
            self.last_measurement = {self.heads.targets[q]: v for q, v in m_stats.items()}
        return loss, stats, valid
