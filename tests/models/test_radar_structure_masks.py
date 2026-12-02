# tests/models/test_radar_structure_masks.py

"""Structure masks as an extra RADAR training signal: without them the pooler is unchanged; the prior (option 2)
starts as the identity and then moves attention into the mask; mask tokens (option 3) reach only their structure;
the returned attention matches the fused path; the attention loss (option 1) is a KL that trains the queries and is
a zero that still depends on the attention when no row has a mask; the mask source maps cache channels to trained
structures; the builder's geometry follows the token cache's crop."""

import os
import tempfile
import unittest

import numpy as np
import torch

from evals.radar_frozen.build_mask_cache import token_coverage
from src.datasets.radar_masks import StructureMaskSource
from src.datasets.radar_token_cache import TokenCacheWriter
from src.models.radar.model import mask_attention_loss
from src.models.radar.structure_pooler import StructurePooler

D, GRID, S, C = 16, (2, 2, 2), 3, 2
L = 8


def make(**kw):
    torch.manual_seed(0)
    return StructurePooler(embed_dim=D, num_structures=S, token_grid=GRID, num_view_classes=5,
                           num_acquisition_classes=2, depth=2, num_heads=4, proj_dim=8, **kw).eval()


def inputs(B=2):
    g = torch.Generator().manual_seed(1)
    tokens = torch.randn(B, C, L, D, generator=g)
    valid = torch.ones(B, C, dtype=torch.bool)
    eligible = torch.ones(B, S, C, dtype=torch.bool)
    eligible[:, 2] = False
    eligible[:, 2, 1] = True                                   # structure 2: clip 1 only
    ids = torch.tensor([[0, 1]] * B)
    mask = torch.zeros(B, C, L, S)
    mask[:, 0, :3, 0] = 1.0                                    # structure 0: tokens 0-2 of clip 0
    mask[:, 1, 4:, 1] = 0.5                                    # structure 1: tokens 4-7 of clip 1, half covered
    mask_valid = mask.sum(dim=2) > 0
    return (tokens, valid, eligible, ids, ids), {"clip_mask": mask, "clip_mask_valid": mask_valid}


class TestPoolerMasks(unittest.TestCase):

    def test_off_is_unchanged(self):
        base, opt_in = make(), make(mask_prior=True, mask_tokens=True)
        for name, p in base.named_parameters():
            self.assertTrue(torch.equal(p, dict(opt_in.named_parameters())[name]), name)
        args, masks = inputs()
        a = base(*args)
        b = base(*args, **masks)                               # masks given to a pooler without options: ignored
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_prior_starts_as_identity(self):
        base, prior = make(), make(mask_prior=True)
        args, masks = inputs()
        for x, y in zip(base(*args), prior(*args, **masks)):
            self.assertTrue(torch.allclose(x.float(), y.float(), atol=1e-5))

    def test_prior_moves_attention_into_mask(self):
        prior = make(mask_prior=True)
        args, masks = inputs()
        before = prior(*args, **masks, return_attention=True)[3]
        with torch.no_grad():
            prior.mask_prior_scale.fill_(2.0)
        after = prior(*args, **masks, return_attention=True)[3]
        inside = lambda a: a[:, 0, :3].sum()                   # structure 0, clip 0 tokens 0-2
        self.assertGreater(float(inside(after).detach()), float(inside(before).detach()))
        self.assertTrue(torch.allclose(after[:, 2], before[:, 2]))       # structure 2 has no mask: unchanged

    def test_mask_tokens_reach_only_their_structure(self):
        pooler = make(mask_tokens=True)
        args, masks = inputs()
        base = pooler(*args, **masks)[1]
        moved = {k: v.clone() for k, v in masks.items()}
        moved["clip_mask"][:, 1, :, 1] = 0.0
        moved["clip_mask"][:, 1, :4, 1] = 1.0                  # change structure 1's mask only
        out = pooler(*args, **moved)[1]
        self.assertFalse(torch.allclose(out[:, 1], base[:, 1]))
        self.assertTrue(torch.allclose(out[:, 0], base[:, 0]))
        self.assertTrue(torch.allclose(out[:, 2], base[:, 2]))

    def test_masks_required_when_on(self):
        args, _ = inputs()
        with self.assertRaises(ValueError):
            make(mask_prior=True)(*args)

    def test_attention_matches_fused_path(self):
        pooler = make(mask_prior=True, mask_tokens=True)
        args, masks = inputs()
        with torch.no_grad():
            pooler.mask_prior_scale.fill_(1.0)
        fused = pooler(*args, **masks)
        explicit = pooler(*args, **masks, return_attention=True)
        for x, y in zip(fused, explicit[:3]):
            self.assertTrue(torch.allclose(x.float(), y.float(), atol=1e-5))
        attn = explicit[3]
        self.assertEqual(attn.shape, (2, S, C * L))
        self.assertTrue(bool((attn.sum(dim=-1) <= 1 + 1e-5).all()))
        self.assertTrue(torch.allclose(attn[:, 2, :L], torch.zeros(2, L)))   # structure 2 cannot read clip 0


class TestAttentionLoss(unittest.TestCase):

    def test_kl_trains_queries(self):
        pooler = make()
        args, masks = inputs()
        _, _, _, attn = pooler(*args, return_attention=True)
        loss, stats = mask_attention_loss(attn, masks["clip_mask"], masks["clip_mask_valid"], args[2], args[1])
        self.assertGreaterEqual(float(loss), 0.0)
        self.assertEqual(stats["rows"], 4)                     # 2 studies x structures 0 and 1
        loss.backward()
        self.assertGreater(float(pooler.queries.grad.abs().sum()), 0.0)

    def test_optimising_moves_attention_inside(self):
        pooler = make()
        args, masks = inputs()
        opt = torch.optim.Adam(pooler.parameters(), lr=1e-2)
        first = None
        for _ in range(40):
            attn = pooler(*args, return_attention=True)[3]
            loss, stats = mask_attention_loss(attn, masks["clip_mask"], masks["clip_mask_valid"], args[2], args[1])
            first = first if first is not None else stats
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(stats["kl"], first["kl"])
        self.assertGreater(stats["inside"], first["inside"])

    def test_no_row_is_zero_with_graph(self):
        pooler = make()
        args, masks = inputs()
        attn = pooler(*args, return_attention=True)[3]
        loss, stats = mask_attention_loss(attn, masks["clip_mask"], torch.zeros_like(masks["clip_mask_valid"]),
                                          args[2], args[1])
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(stats["rows"], 0)
        self.assertTrue(loss.requires_grad)


class TestMaskSource(unittest.TestCase):

    def test_channels_and_qc(self):
        with tempfile.TemporaryDirectory() as root:
            w = TokenCacheWriter(root, GRID, 2, provenance={"structures": ["la", "lv"]})
            w.add("a.mp4", np.full((L, 2), 0.25, np.float32), qc_la=True, qc_lv=False)
            w.close()
            source = StructureMaskSource(root, ["lv", "rv", "la"])
            cover, usable = source.item("a.mp4")
            self.assertEqual(cover.shape, (L, 3))
            self.assertEqual(usable.tolist(), [False, False, True])           # lv failed QC, rv not in the cache
            self.assertTrue(torch.allclose(cover[:, 2], torch.full((L,), 0.25)))
            self.assertEqual(float(cover[:, 0].sum()), 0.0)
            none_cover, none_usable = source.item("b.mp4")
            self.assertFalse(bool(none_usable.any()))


class TestGeometry(unittest.TestCase):

    def test_full_mask_covers_every_token(self):
        frames = np.ones((4, 1, 256, 256), np.float32)
        for transform in ("eval", "eval_full_squash"):
            cover = token_coverage(frames, (2, 4, 4), 64, transform, (480, 640))
            self.assertTrue(np.allclose(cover, 1.0), transform)

    def test_centre_crop_drops_the_sides(self):
        frames = np.zeros((2, 1, 256, 256), np.float32)
        frames[:, :, :, :32] = 1.0             # the leftmost eighth of a wide frame
        squash = token_coverage(frames, (1, 4, 4), 64, "eval_full_squash", (480, 960))
        crop = token_coverage(frames, (1, 4, 4), 64, "eval", (480, 960))
        self.assertGreater(squash.sum(), 0)
        self.assertEqual(float(crop.sum()), 0.0)              # the centre crop of a 2:1 frame keeps no left eighth


class TestTrainingWithMasks(unittest.TestCase):
    """The training loop with a mask cache: all three options train, log the mask loss, and refuse a mask cache of
    another token cache; a run without masks keeps its fingerprint."""

    def setUp(self):
        from tests.models.radar_synthetic import GRID as SGRID, make_synthetic
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = make_synthetic(self.tmp.name)
        from src.datasets.radar_token_cache import TokenCache
        cache = TokenCache(self.paths["cache_dir"])
        self.masks = os.path.join(self.tmp.name, "masks")
        w = TokenCacheWriter(self.masks, SGRID, 2, provenance={"structures": ["lv", "la"],
                                                               "token_cache_index_sha256": cache.meta["index_sha256"]})
        g = np.random.default_rng(0)
        for clip in cache.index.clip_id:
            if clip.endswith("-c0"):                             # the A4C clip of every study
                w.add(clip, g.uniform(0, 1, (int(np.prod(SGRID)), 2)).astype(np.float32), qc_lv=True, qc_la=True)
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, **mask_options):
        from tests.models.radar_synthetic import synthetic_config
        config = synthetic_config(self.paths, epochs=1)
        config["data"]["masks"] = {"cache_dir": self.masks}
        config["model"]["masks"] = {k: v for k, v in mask_options.items() if k in ("prior", "tokens")}
        if "weight" in mask_options:
            config["loss"]["mask_attention_weight"] = mask_options["weight"]
        return config

    def test_all_options_train_and_log(self):
        import json
        from evals.radar_frozen.train import train
        out = os.path.join(self.tmp.name, "run")
        summary = train(self.config(prior=True, tokens=True, weight=0.5), out)
        self.assertTrue(all(np.isfinite(summary["losses"])))
        lines = [json.loads(x) for x in open(os.path.join(out, "log.jsonl"))]
        self.assertTrue(any(x.get("mask", {}).get("rows", 0) > 0 for x in lines))

    def test_without_masks_keeps_fingerprint(self):
        from evals.radar_frozen.train import fingerprint
        from src.datasets.radar_token_cache import TokenCache
        from src.models.radar.routing import load_routing, DEFAULT_ROUTING
        from tests.models.radar_synthetic import synthetic_config
        routing, cache = load_routing(DEFAULT_ROUTING), TokenCache(self.paths["cache_dir"])
        a = fingerprint(synthetic_config(self.paths), routing, cache, 16)["sha256"]
        b = fingerprint(synthetic_config(self.paths), routing, cache, 16, masks=None)["sha256"]
        self.assertEqual(a, b)

    def test_refuses_another_token_cache(self):
        from evals.radar_frozen.train import train
        other = os.path.join(self.tmp.name, "other")
        w = TokenCacheWriter(other, (2, 2, 2), 2, provenance={"structures": ["lv", "la"],
                                                             "token_cache_index_sha256": "0" * 64})
        w.close()
        config = self.config(weight=0.5)
        config["data"]["masks"]["cache_dir"] = other
        with self.assertRaises(ValueError):
            train(config, os.path.join(self.tmp.name, "run2"))


if __name__ == "__main__":
    unittest.main()
