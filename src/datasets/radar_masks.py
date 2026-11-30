# src/datasets/radar_masks.py

"""Structure masks on the RADAR token grid, read from a mask cache (`evals/radar_frozen/build_mask_cache.py`).

A mask cache is a `TokenCache` whose "tokens" are per-token mask coverages: each clip's array is [T * H * W, M], the
fraction (0 to 1) of each token's patch, over its tubelet's frames, covered by the mask of structure m. Its
`meta.json` provenance names the M structures (`structures`, RADAR structure names) and its index has one boolean
column `qc_<structure>` per structure: the mask passed the segmenter's quality control on that clip. A clip that is
not in the cache (a colour clip, a view the segmenter does not cover) has no mask.

`StructureMaskSource.item(clip_id)` gives ([L, S] coverage over the run's trained structures, [S] usable), zero and
False for a structure the cache does not hold, a failed QC or a clip without masks.
"""

import hashlib

import numpy as np
import torch

from src.datasets.radar_token_cache import TokenCache


class StructureMaskSource:

    def __init__(self, cache, structures):
        if not isinstance(cache, TokenCache):
            cache = TokenCache(cache)
        names = list(cache.meta.get("provenance", {}).get("structures", []))
        if len(names) != cache.shape[1]:
            raise ValueError("The mask cache's provenance must name one structure per channel.")
        missing = [f"qc_{n}" for n in names if f"qc_{n}" not in cache.index.columns]
        if missing:
            raise ValueError(f"The mask cache index lacks {missing}.")
        self.cache = cache
        self.structures = list(structures)
        # channel j of the cache -> index of that structure among the trained ones (channels of untrained ones dropped)
        self.channels = [(j, self.structures.index(n)) for j, n in enumerate(names) if n in self.structures]
        if not self.channels:
            raise ValueError(f"The mask cache holds {names}, none of which is trained ({self.structures}).")
        qc = cache.index[[f"qc_{n}" for n in names]].astype(str).apply(lambda c: c.str.lower() == "true")
        self.qc = dict(zip(cache.index.clip_id.astype(str), qc.to_numpy(dtype=bool)))
        self.L = cache.shape[0]

    def __contains__(self, clip_id):
        return str(clip_id) in self.qc

    def item(self, clip_id):
        """([L, S] float coverage, [S] bool usable) of one clip over the trained structures."""
        S = len(self.structures)
        cover, usable = torch.zeros(self.L, S), torch.zeros(S, dtype=torch.bool)
        clip_id = str(clip_id)
        if clip_id not in self.qc:
            return cover, usable
        array, qc = self.cache.load(clip_id), self.qc[clip_id]
        for j, s in self.channels:
            if qc[j]:
                cover[:, s] = array[:, j].clamp(0.0, 1.0)
                usable[s] = bool(cover[:, s].sum() > 0)
        return cover, usable

    def record(self):
        """What fixes the masks a run reads (part of its fingerprint)."""
        return {"cache_meta": self.cache.meta,
                "channels": [[self.cache.meta["provenance"]["structures"][j], self.structures[s]]
                             for j, s in self.channels],
                "qc_sha256": hashlib.sha256(np.packbits(np.stack([self.qc[c] for c in sorted(self.qc)]))
                                            .tobytes()).hexdigest() if self.qc else None}
