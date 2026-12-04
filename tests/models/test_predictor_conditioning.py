# tests/models/test_predictor_conditioning.py

"""Predictor-only view/acquisition/kind conditioning of encoder v3 (`model.predictor_conditioning`), on a CPU
vit_tiny: off by default with the same state_dict and the same outputs as before; on, three embedding tables only in
the predictor, zero at start (so the first step equals the unconditioned predictor's), ids that change the
prediction, `unknown` for missing ids; the training drop to `unknown`; the vocabulary and labels checksum kept in
checkpoints, with resume and cooldown refused when the setting flips or the table changes; the clip-length order
kept and checked; and initialisation from an unconditioned predictor only when asked."""

import logging
import os
import tempfile
import unittest

import numpy as np
import torch

from app.vjepa_2_1.utils import (
    CLIP_LENGTHS_KEY,
    check_clip_lengths,
    clip_lengths_record,
    init_video_model,
    load_checkpoint,
    load_pretrained_weights,
    predictor_conditioning_keys,
    predictor_conditioning_kwargs,
)
from src.datasets.utils import clip_conditioning as cc
from src.masks.multiseq_multiblock3d import MaskCollator

CROP, PATCH, TUBELET = 64, 16, 2
MASKS = [
    {"aspect_ratio": [0.75, 1.5], "num_blocks": 8, "spatial_scale": [0.15, 0.15], "temporal_scale": [1.0, 1.0],
     "max_temporal_keep": 1.0},
    {"aspect_ratio": [0.75, 1.5], "num_blocks": 2, "spatial_scale": [0.7, 0.7], "temporal_scale": [1.0, 1.0],
     "max_temporal_keep": 1.0},
]
MODEL = dict(model_name="vit_tiny", crop_size=CROP, max_num_frames=4, tubelet_size=TUBELET, pred_depth=4,
             pred_embed_dim=96, use_rope=True, use_mask_tokens=True, num_mask_tokens=len(MASKS) * 2,
             zero_init_mask_tokens=True, return_all_tokens=True, n_output_distillation=4, modality_embedding=True,
             img_temporal_dim_size=1, interpolate_rope=True, uniform_power=True)
CONDITIONED = predictor_conditioning_kwargs({"labels": "unused.csv"})


def build(seed=0, **kw):
    torch.manual_seed(seed)
    return init_video_model(torch.device("cpu"), **MODEL, **kw)


def batch(seed=0, videos=3, stills=2):
    """A collated batch of 4-frame clips and 2-frame stills (two clip lengths), with [view, acquisition] labels."""
    g = torch.Generator().manual_seed(seed)
    items = [([torch.randn(3, 4, CROP, CROP, generator=g)], np.array([6, 0, 0]), [np.arange(4)])
             for _ in range(videos)]
    items += [([torch.randn(3, 2, CROP, CROP, generator=g)], np.array([cc.UNKNOWN_VIEW, 2, 1]),
               [np.zeros(2, dtype=np.int64)]) for _ in range(stills)]
    torch.manual_seed(seed)
    groups = MaskCollator(MASKS, [4, 2], crop_size=CROP, patch_size=PATCH, tubelet_size=TUBELET)(items)
    return ([g[0][0][0] for g in groups], [g[1] for g in groups], [g[2] for g in groups], [g[0][1] for g in groups])


class Quiet(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        logging.disable(logging.INFO)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)


class TestOffByDefault(Quiet):

    def test_same_state_dict_and_outputs_without_the_option(self):
        e0, p0 = build()
        e1, p1 = build(**predictor_conditioning_kwargs(None))
        self.assertEqual(predictor_conditioning_kwargs(None), {"num_view_classes": 0, "num_acquisition_classes": 0,
                                                              "num_kind_classes": 0})
        for not_a_section in ({}, False, [], "on"):  # refused, never read as on (or silently off)
            with self.assertRaises(cc.ConditioningError):
                predictor_conditioning_kwargs(not_a_section)
        for a, b in ((e0, e1), (p0, p1)):
            sa, sb = a.state_dict(), b.state_dict()
            self.assertEqual(list(sa), list(sb))
            for k in sa:
                self.assertTrue(torch.equal(sa[k], sb[k]), k)
        self.assertEqual(predictor_conditioning_keys(p0), [])
        clips, me, mp, _ = batch()
        z = e0(clips, me, training_mode=True)
        before, _ = p0(z, me, mp)                         # upstream call: mask token = position in the batch
        after, _ = p1(z, me, mp, mask_indices=[0, 1])     # the trainer's call: position in dataset_fpcs
        for xs, ys in zip(before, after):
            for x, y in zip(xs, ys):
                self.assertTrue(torch.equal(x, y))
        with self.assertRaisesRegex(ValueError, "without"):
            p0(z, me, mp, conditioning=[torch.zeros(len(c), 3, dtype=torch.long) for c in clips])


class TestConditionedPredictor(Quiet):

    def test_only_the_predictor_gains_three_tables_and_other_weights_are_unchanged(self):
        e0, p0 = build()
        e1, p1 = build(**CONDITIONED)
        self.assertEqual(list(e0.state_dict()), list(e1.state_dict()))
        extra = set(p1.state_dict()) - set(p0.state_dict())
        self.assertEqual(extra, {"backbone.view_embed", "backbone.acquisition_embed", "backbone.kind_embed"})
        self.assertEqual(sorted(predictor_conditioning_keys(p1)), sorted(extra))
        self.assertEqual(tuple(p1.backbone.view_embed.shape), (cc.NUM_VIEWS + 1, 96))
        self.assertEqual(tuple(p1.backbone.acquisition_embed.shape), (cc.NUM_ACQUISITIONS + 1, 96))
        self.assertEqual(tuple(p1.backbone.kind_embed.shape), (cc.NUM_KINDS + 1, 96))
        s0, s1 = p0.state_dict(), p1.state_dict()
        for k in s0:  # the tables draw no random numbers: every other weight is initialised as without them
            self.assertTrue(torch.equal(s0[k], s1[k]), k)
        self.assertEqual(float(p1.backbone.view_embed.abs().sum()), 0.0)

    def test_zero_start_equals_the_unconditioned_predictor_and_ids_matter_once_learned(self):
        e0, p0 = build()
        _, p1 = build(**CONDITIONED)
        clips, me, mp, ids = batch()
        z = e0(clips, me, training_mode=True)
        plain, _ = p0(z, me, mp, mask_indices=[0, 1])
        start, _ = p1(z, me, mp, mask_indices=[0, 1], conditioning=ids)
        for xs, ys in zip(plain, start):
            for x, y in zip(xs, ys):
                self.assertTrue(torch.equal(x, y))
        with torch.no_grad():
            p1.backbone.view_embed.normal_()
            p1.backbone.acquisition_embed.normal_()
            p1.backbone.kind_embed.normal_()
        a, _ = p1(z, me, mp, mask_indices=[0, 1], conditioning=ids)
        other = [i.clone() for i in ids]
        other[0][:, 0] = 3
        b, _ = p1(z, me, mp, mask_indices=[0, 1], conditioning=other)
        self.assertFalse(torch.allclose(a[0][0], b[0][0]))          # another view changes the video predictions
        self.assertTrue(torch.equal(a[1][0], b[1][0]))              # the stills' ids did not change
        unknown = [torch.tensor(cc.UNKNOWN_IDS).expand(len(i), 3) for i in ids]
        u, _ = p1(z, me, mp, mask_indices=[0, 1], conditioning=unknown)
        n, _ = p1(z, me, mp, mask_indices=[0, 1])                  # no ids: every sample unknown
        self.assertTrue(torch.equal(u[0][0], n[0][0]))

    def test_gradients_reach_the_used_rows_and_bad_ids_are_refused(self):
        e, p = build(**CONDITIONED)
        clips, me, mp, ids = batch()
        z = e(clips, me, training_mode=True)
        out, ctx = p(z, me, mp, mask_indices=[0, 1], conditioning=ids)
        sum(o.float().pow(2).mean() for os_ in out for o in os_).backward()
        g = p.backbone.view_embed.grad
        used = {6, cc.UNKNOWN_VIEW}
        for row in range(cc.NUM_VIEWS + 1):
            self.assertEqual(bool(g[row].abs().sum() > 0), row in used, row)
        bad = [i.clone() for i in ids]
        bad[0][0, 1] = cc.NUM_ACQUISITIONS + 1
        with self.assertRaisesRegex(ValueError, "outside"):
            p(z, me, mp, mask_indices=[0, 1], conditioning=bad)


class TestMaskTokenPerClipLength(Quiet):

    def test_a_clip_length_keeps_its_token_whichever_lengths_the_batch_holds(self):
        e, p = build()
        clips, me, mp, _ = batch(videos=0, stills=3)   # a batch of stills only: one group, at position 0
        self.assertEqual(clips[0].shape[2], 2)
        z = e(clips, me, training_mode=True)
        out, _ = p(z, me, mp, mask_indices=[1])         # the trainer's index: 2 frames is dataset_fpcs' 2nd length
        sum(o.float().pow(2).mean() for o in out[0]).backward()
        tokens = p.backbone.mask_tokens
        self.assertTrue(tokens[0].grad is None or float(tokens[0].grad.abs().sum()) == 0.0)
        self.assertGreater(float(tokens[1].grad.abs().sum()), 0.0)


class TestDropToUnknown(unittest.TestCase):

    def test_each_id_is_dropped_independently_at_the_given_rate(self):
        ids = torch.stack([torch.arange(10000) % cc.NUM_VIEWS, torch.arange(10000) % cc.NUM_ACQUISITIONS,
                           torch.arange(10000) % cc.NUM_KINDS], 1)
        self.assertIs(cc.drop_to_unknown(ids, 0.0), ids)
        out = cc.drop_to_unknown(ids, 0.3, generator=torch.Generator().manual_seed(0))
        dropped = out != ids
        for col, unknown in enumerate(cc.UNKNOWN_IDS):
            self.assertAlmostEqual(float(dropped[:, col].float().mean()), 0.3, delta=0.02)
            self.assertTrue(bool((out[dropped[:, col], col] == unknown).all()))
        both = float((dropped[:, 0] & dropped[:, 1]).float().mean())
        self.assertAlmostEqual(both, 0.09, delta=0.015)   # independent: 0.3 x 0.3
        self.assertEqual(out.dtype, ids.dtype)

    def test_generators_seeded_per_rank_drop_different_ids(self):
        ids = torch.zeros(4096, 3, dtype=torch.long)
        a = cc.drop_to_unknown(ids, 0.3, generator=torch.Generator().manual_seed(11))
        b = cc.drop_to_unknown(ids, 0.3, generator=torch.Generator().manual_seed(12))
        self.assertFalse(torch.equal(a, b))
        state = torch.get_rng_state()
        cc.drop_to_unknown(ids, 0.3, generator=torch.Generator().manual_seed(11))
        self.assertTrue(torch.equal(torch.get_rng_state(), state))   # the global stream is not drawn from


class TestCheckpoints(Quiet):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def save(self, name, encoder, predictor, record=None, clip_lengths=None):
        opt = torch.optim.AdamW(list(encoder.parameters()) + list(predictor.parameters()))
        ck = {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "opt": opt.state_dict(),
              "scaler": None, "target_encoder": encoder.state_dict(), "epoch": 3}
        if record is not None:
            ck[cc.CHECKPOINT_KEY] = record
        if clip_lengths is not None:
            ck[CLIP_LENGTHS_KEY] = clip_lengths
        path = os.path.join(self.tmp, name)
        torch.save(ck, path)
        return path

    def test_resume_and_cooldown_refuse_a_flipped_setting(self):
        record = cc.vocabulary_record(0.3)
        e0, p0 = build()
        e1, p1 = build(**CONDITIONED)
        plain = self.save("plain.pth.tar", e0, p0)
        conditioned = self.save("conditioned.pth.tar", e1, p1, record)
        opt = torch.optim.AdamW(list(e1.parameters()) + list(p1.parameters()))
        for is_anneal in (False, True):
            with self.subTest(cooldown=is_anneal):
                with self.assertRaisesRegex(cc.ConditioningError, "without model.predictor_conditioning"):
                    load_checkpoint(plain, e1, p1, e1, opt, None, is_anneal=is_anneal,
                                    predictor_conditioning=record)
                with self.assertRaisesRegex(cc.ConditioningError, "has it off"):
                    load_checkpoint(conditioned, e0, p0, e0, opt, None, is_anneal=is_anneal)
                with self.assertRaisesRegex(cc.ConditioningError, "drop probability"):
                    load_checkpoint(conditioned, e1, p1, e1, opt, None, is_anneal=is_anneal,
                                    predictor_conditioning=cc.vocabulary_record(0.5))
                load_checkpoint(conditioned, e1, p1, e1, opt, None, is_anneal=is_anneal,
                                predictor_conditioning=record)
        opt0 = torch.optim.AdamW(list(e0.parameters()) + list(p0.parameters()))
        self.assertEqual(load_checkpoint(plain, e0, p0, e0, opt0, None)[5], 3)  # off/off: as before

    def test_a_changed_vocabulary_is_refused(self):
        saved = cc.vocabulary_record(0.3)
        saved["views"] = saved["views"][::-1]
        with self.assertRaisesRegex(cc.ConditioningError, "vocabularies"):
            cc.check_resume({cc.CHECKPOINT_KEY: saved}, cc.vocabulary_record(0.3))

    def test_vocabulary_record_gives_every_id_its_name(self):
        record = cc.vocabulary_record(0.3)
        self.assertEqual(record["version"], cc.VERSION)
        for name in ("A4C", "PSAX_MID", "OTHER", ""):
            self.assertEqual(record["views"][cc.view_id(name)], cc.VIEWS[cc.view_id(name)]
                             if cc.view_id(name) < cc.NUM_VIEWS else cc.UNKNOWN)
        self.assertEqual(record["views"][-1], cc.UNKNOWN)
        self.assertEqual(record["acquisitions"], [*cc.ACQUISITIONS, cc.UNKNOWN])
        self.assertEqual(record["kinds"], ["video", "still", cc.UNKNOWN])

    def test_a_rebuilt_labels_table_is_refused_unless_accepted(self):
        saved = {**cc.vocabulary_record(0.3), "labels_sha256": "a" * 64}
        current = {**cc.vocabulary_record(0.3), "labels_sha256": "b" * 64}
        with self.assertRaisesRegex(cc.ConditioningError, "accept_new_labels: true"):
            cc.check_resume({cc.CHECKPOINT_KEY: saved}, current)
        cc.check_resume({cc.CHECKPOINT_KEY: saved}, current, accept_new_labels=True)
        with self.assertRaisesRegex(cc.ConditioningError, "drop probability"):   # only the table may change
            cc.check_resume({cc.CHECKPOINT_KEY: saved}, {**current, "unknown_prob": 0.5}, accept_new_labels=True)
        cc.check_resume({cc.CHECKPOINT_KEY: saved}, dict(saved))

    def test_the_clip_length_order_is_kept(self):
        self.assertIsNone(clip_lengths_record([16, 16, 16]))
        self.assertEqual(clip_lengths_record([16] * 10 + [2]), [16, 2])
        check_clip_lengths({}, None)                                  # v2 checkpoint, single length: as before
        check_clip_lengths({}, [16, 2])                               # no record: loads (with a warning)
        check_clip_lengths({CLIP_LENGTHS_KEY: [16, 2]}, [16, 2])
        for current in ([2, 16], None):
            with self.assertRaisesRegex(ValueError, "keep the order"):
                check_clip_lengths({CLIP_LENGTHS_KEY: [16, 2]}, current)

    def test_unconditioned_predictor_initialises_a_conditioned_run_only_when_asked(self):
        e0, p0 = build(seed=1)
        source = self.save("plain.pth.tar", e0, p0)
        e1, p1 = build(seed=2, **CONDITIONED)
        with self.assertRaisesRegex(RuntimeError, "init_predictor_conditioning_fresh"):
            load_pretrained_weights(source, e1, p1, e1)
        e1, p1 = build(seed=2, **CONDITIONED)
        load_pretrained_weights(source, e1, p1, e1, fresh_predictor_conditioning=True)
        for k, v in p0.state_dict().items():
            self.assertTrue(torch.equal(p1.state_dict()[k], v), k)
        self.assertEqual(float(p1.backbone.view_embed.abs().sum()), 0.0)
        # A conditioned source into an unconditioned run is refused (strict).
        conditioned = self.save("conditioned.pth.tar", e1, p1, cc.vocabulary_record(0.3))
        e2, p2 = build()
        with self.assertRaisesRegex(RuntimeError, "does not match the predictor"):
            load_pretrained_weights(conditioned, e2, p2, e2)
        # A conditioned source loads strictly into a conditioned run (the flag changes nothing then).
        e3, p3 = build(seed=3, **CONDITIONED)
        load_pretrained_weights(conditioned, e3, p3, e3, fresh_predictor_conditioning=True)
        self.assertTrue(torch.equal(p3.backbone.view_embed, p1.backbone.view_embed))

    def test_resume_cooldown_and_init_refuse_a_reordered_clip_lengths(self):
        e, p = build()
        path = self.save("two_lengths.pth.tar", e, p, clip_lengths=[4, 2])
        opt = torch.optim.AdamW(list(e.parameters()) + list(p.parameters()))
        for is_anneal in (False, True):
            with self.assertRaisesRegex(ValueError, "keep the order"):
                load_checkpoint(path, e, p, e, opt, None, is_anneal=is_anneal, clip_lengths=[2, 4])
        load_checkpoint(path, e, p, e, opt, None, clip_lengths=[4, 2])
        with self.assertRaisesRegex(ValueError, "keep the order"):
            load_pretrained_weights(path, e, p, e, clip_lengths=[2, 4])
        load_pretrained_weights(self.save("one_length.pth.tar", e, p), e, p, e, clip_lengths=[4, 2])


if __name__ == "__main__":
    unittest.main()
