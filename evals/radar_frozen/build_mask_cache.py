# evals/radar_frozen/build_mask_cache.py

"""Pool structure masks onto the token grid of a RADAR token cache: one [T * H * W, M] array per clip, the fraction of
each token's patch (over its tubelet's frames) that the mask of structure m covers. RADAR reads it as an extra
training signal beside the caption (`data.masks`, src/datasets/radar_masks.py); the captions are not changed.

Masks come from the apical structure segmenter run (HeartWise-AI/DicomVideoProcessing,
pipelines/echo_deepecho/structure_masks): per clip, `masks/<aa>/<mask_id>.npz` holds bit-packed masks of the first
frames ([T, 5, 256, 256]: LV cavity, LV epicardium, LA, RV, RA, each frame squashed to 256 x 256), and the run's
tables hold per-structure QC flags (`<s>_qc_pass`). `--clip-map` (parquet with `path` and `clip_id`) maps a video
path, the token cache's clip id, to the run's hashed `mask_id`.

RADAR structures and their masks (`STRUCTURES`): lv <- LV epicardium (the whole ventricle, myocardium included; QC
needs both the cavity and the epicardium), la, rv, ra <- their chambers. A structure the clip's view does not use, a
failed QC, or a structure absent from every sampled frame is stored as zero coverage with `qc_<s>` False.

The frames and the geometry are those the token cache encoded, read from its `meta.json` provenance: the same clip
sampler (`frames_per_clip`, `frame_step` or `fps`, `fractional_frame_step`; black padding frames have no mask), and
the same spatial transform: `eval` (short side resized to resolution * 256 / 224, centre crop) or
`eval_full_squash*` (whole frame squashed to resolution x resolution). The video is decoded only to get those frame
indices and the frame size. A clip of the token cache without masks is left out of the mask cache (RADAR then gives
it no mask). `<out>` must be outside the repository: clip ids are file paths.

Usage:
    python -m evals.radar_frozen.build_mask_cache --token-cache <cache> --mask-run <run> \\
        --clip-map <run>/private/clip_list.parquet --tables <run>/tables_phasefix --out <folder> [--workers 32]
"""

import argparse
import glob
import hashlib
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from src.datasets.radar_study_dataset import file_sha256 as _sha256
from src.datasets.radar_token_cache import TokenCache, TokenCacheWriter

MASK_CHANNELS = ("lv", "epi", "la", "rv", "ra")                 # channel order of the segmenter's npz files
STRUCTURES = {"lv": ("epi", ("lv", "epi")), "la": ("la", ("la",)), "rv": ("rv", ("rv",)), "ra": ("ra", ("ra",))}
MASK_SIZE = 256


def token_coverage(frames, token_grid, resolution, transform, frame_hw):
    """[T * H * W, M] coverage from mask frames [F, M, 256, 256] float (one per sampled frame, zeros for a padding
    frame) of a video whose frames are `frame_hw` (height, width) pixels, under the token cache's `transform`."""
    T, H, W = token_grid
    F, M = frames.shape[:2]
    if F % T or resolution % H or resolution % W:
        raise ValueError("The frames and the resolution must divide into the token grid.")
    out = np.zeros((F, M, resolution, resolution), np.float32)
    h0, w0 = frame_hw
    for f in range(F):
        hwc = np.ascontiguousarray(frames[f].transpose(1, 2, 0))
        if transform == "eval":
            short = int(resolution * 256 / 224)
            nh, nw = (int(short * h0 / w0), short) if w0 < h0 else (short, int(short * w0 / h0))
            big = cv2.resize(hwc, (nw, nh), interpolation=cv2.INTER_LINEAR).reshape(nh, nw, M)
            y1, x1 = int(round((nh - resolution) / 2.0)), int(round((nw - resolution) / 2.0))
            img = big[y1:y1 + resolution, x1:x1 + resolution]
        elif transform.startswith("eval_full_squash"):
            img = cv2.resize(hwc, (resolution, resolution), interpolation=cv2.INTER_AREA).reshape(resolution,
                                                                                               resolution, M)
        else:
            raise ValueError(f"Unknown token cache transform {transform!r}.")
        out[f] = img.transpose(2, 0, 1)
    ph, pw, tub = resolution // H, resolution // W, F // T
    pooled = out.reshape(T, tub, M, H, ph, W, pw).mean(axis=(1, 4, 6))          # [T, M, H, W]
    return np.clip(pooled.transpose(0, 2, 3, 1).reshape(T * H * W, M), 0.0, 1.0)


def _sampler(data):
    from evals.radar_frozen.build_token_cache import clip_timing
    from src.datasets.video_study_dataset import make_clip_loader
    return make_clip_loader(int(data["frames_per_clip"]), **clip_timing(data), random_clip_sampling=False)


_STATE = {}


def _init(data, grid, mask_run):
    _STATE.update(loader=_sampler(data), data=data, grid=grid, mask_run=mask_run)


def _one(job):
    """(clip_id, coverage [L, M] or None, qc flags) of one clip."""
    clip_id, mask_id, qc = job
    path = os.path.join(_STATE["mask_run"], "masks", mask_id[:2], f"{mask_id}.npz")
    if not os.path.exists(path):
        return clip_id, None, None
    data, fpc = _STATE["data"], int(_STATE["data"]["frames_per_clip"])
    buffer, indices = _STATE["loader"].loadvideo_decord(clip_id, fpc)
    if buffer is None or len(buffer) == 0:
        return clip_id, None, None
    z = np.load(path)
    shape = tuple(int(v) for v in z["masks_shape"])
    masks = np.unpackbits(z["masks"], axis=-1)[..., :shape[-1]].astype(bool)      # [Tm, 5, 256, 256]
    kept = dict(zip(MASK_CHANNELS, z["kept"].tolist()))
    idx = np.asarray(indices[0]).astype(int)[:fpc]
    frames = np.zeros((fpc, len(STRUCTURES), MASK_SIZE, MASK_SIZE), np.float32)
    for f, i in enumerate(idx):
        if 0 <= i < shape[0]:
            for m, (channel, _) in enumerate(STRUCTURES.values()):
                frames[f, m] = masks[i, MASK_CHANNELS.index(channel)]
    cover = token_coverage(frames, _STATE["grid"], int(data["resolution"]), data["transform"], buffer.shape[1:3])
    flags = {f"qc_{s}": bool(qc[s] and all(kept[c] for c in needs) and cover[:, m].sum() > 0)
             for m, (s, (_, needs)) in enumerate(STRUCTURES.items())}
    return clip_id, cover, flags


def read_qc(tables):
    """{mask_id: {structure: QC passed}} from the segmenter's tables (status ok rows)."""
    cols = ["clip_id", "status"] + [f"{c}_qc_pass" for c in MASK_CHANNELS]
    frames = []
    for f in sorted(glob.glob(os.path.join(tables, "*.parquet"))):
        t = pd.read_parquet(f)
        frames.append(t[[c for c in cols if c in t.columns]])
    t = pd.concat(frames)
    t = t[t.status == "ok"]
    ok = {c: t.get(f"{c}_qc_pass", pd.Series(False, index=t.index)).fillna(False).astype(bool).to_numpy()
          for c in MASK_CHANNELS}
    out = {}
    for i, mask_id in enumerate(t.clip_id.astype(str)):
        out[mask_id] = {s: all(ok[c][i] for c in needs) for s, (_, needs) in STRUCTURES.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-cache", required=True)
    ap.add_argument("--mask-run", required=True)
    ap.add_argument("--clip-map", required=True, help="parquet with path and clip_id (the run's hashed mask id)")
    ap.add_argument("--tables", required=True, help="the run's QC tables (tables_phasefix)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    cache = TokenCache(args.token_cache)
    prov = cache.meta.get("provenance", {})
    data = dict(prov.get("data", {}))
    if not data:
        raise ValueError("The token cache has no data provenance: its frame sampling is unknown.")
    grid = [int(v) for v in cache.meta["token_grid"]]
    mapping = pd.read_parquet(args.clip_map, columns=["path", "clip_id"])
    mask_ids = dict(zip(mapping.path.astype(str), mapping.clip_id.astype(str)))
    qc = read_qc(args.tables)
    jobs = [(c, mask_ids[c], qc[mask_ids[c]]) for c in cache.index.clip_id.astype(str)
            if c in mask_ids and mask_ids[c] in qc]
    provenance = {"structures": list(STRUCTURES), "mask_channels": {s: v[0] for s, v in STRUCTURES.items()},
                  "token_cache_index_sha256": cache.meta["index_sha256"], "token_cache_data": data,
                  "mask_run": os.path.abspath(args.mask_run), "clip_map_sha256": _sha256(args.clip_map),
                  "builder_sha256": _sha256(os.path.abspath(__file__)),
                  "qc_tables_sha256": hashlib.sha256("".join(
                      _sha256(f) for f in sorted(glob.glob(os.path.join(args.tables, "*.parquet")))).encode())
                  .hexdigest()}
    writer = TokenCacheWriter(args.out, grid, len(STRUCTURES), dtype="float16", provenance=provenance)
    missing = 0
    with Pool(args.workers, initializer=_init, initargs=(data, grid, args.mask_run)) as pool:
        for k, (clip_id, cover, flags) in enumerate(pool.imap_unordered(_one, jobs, chunksize=8)):
            if cover is None:
                missing += 1
                continue
            writer.add(clip_id, cover, **flags)
            if (k + 1) % 5000 == 0:
                print(f"{k + 1:,} / {len(jobs):,}", flush=True)
    meta = writer.close()
    print(f"token cache clips {len(cache):,}; with a mask run entry {len(jobs):,}; written {meta['n_clips']:,}; "
          f"unreadable or without mask file {missing:,}")


if __name__ == "__main__":
    main()
