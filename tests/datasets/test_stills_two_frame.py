# tests/datasets/test_stills_two_frame.py

"""Encoder v3 stills as 2-frame static clips (`data.stills.frames: 2`) next to 16-frame videos at an exact 12 fps
(`fractional_frame_step`), on CPU:

- a still is read from its PNG as 2 identical frames (one tubelet, every token real), whatever `fps` and the
  fractional option say; a video row of the same loader keeps its exact-rate indices;
- the block masks on a single temporal token are spatial only and never degenerate (a context and a target in
  every sample, disjoint, the same kept fractions as on 16 frames), and a mask of exactly one token no longer
  breaks the collator;
- a batch mixing both clip lengths collates into two groups and trains (forward, backward) with each clip length on
  its own mask token, also for a group of a single still (the context-loss distance weights);
- `data.stills.frames` and `retrain_stills.py snippet --still-frames` (v2 behaviour unchanged without them)."""

import logging
import os
import shutil
import tempfile
import types
import unittest

import numpy as np
import torch
import yaml

from tests.data.test_retrain_stills import PASSED, Fixture  # first: tests/data puts data/ on the path
import retrain_stills as rs
from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance
from app.vjepa_2_1.transforms import make_transforms
from app.vjepa_2_1.utils import init_video_model, token_validity
from src.datasets.utils import frame_sampling as fs
from src.datasets.utils import stills_check as sc
from src.datasets.video_dataset import VideoDataset
from src.masks.multiseq_multiblock3d import MaskCollator, _MaskGenerator

PNG, MP4 = ".png", ".mp4"
# The two mask configurations of the v2 and v3 configs.
MASKS = [
    {"aspect_ratio": [0.75, 1.5], "full_complement": False, "max_keep": None, "max_temporal_keep": 1.0,
     "num_blocks": 8, "spatial_scale": [0.15, 0.15], "temporal_scale": [1.0, 1.0]},
    {"aspect_ratio": [0.75, 1.5], "full_complement": False, "max_keep": None, "max_temporal_keep": 1.0,
     "num_blocks": 2, "spatial_scale": [0.7, 0.7], "temporal_scale": [1.0, 1.0]},
]


class Reader:
    """A decoder stand-in: `n` frames at `fps`."""

    def __init__(self, n, fps):
        self.n, self.fps = n, fps

    def __len__(self):
        return self.n

    def get_avg_fps(self):
        return self.fps

    def seek(self, _):
        pass

    def get_batch(self, indices):
        frames = np.stack([np.full((6, 8, 3), int(i) % 250 + 1, np.uint8) for i in indices])
        return types.SimpleNamespace(asnumpy=lambda: frames)


class TestTwoFrameStillLoading(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import cv2

        logging.disable(logging.INFO)
        cls.root = tempfile.mkdtemp(prefix="stills_2f_")
        cls.image = np.random.default_rng(0).integers(0, 255, (30, 44, 3), dtype=np.uint8)
        cls.png = os.path.join(cls.root, "2022", "1", "st", f"a{PNG}")
        os.makedirs(os.path.dirname(cls.png))
        cv2.imwrite(cls.png, cls.image[..., ::-1])
        cls.stills_csv, cls.video_csv = os.path.join(cls.root, "stills.csv"), os.path.join(cls.root, "train.csv")
        with open(cls.stills_csv, "w") as f:
            f.write(f"{cls.png} 0\n")
        with open(cls.video_csv, "w") as f:
            f.write(f"{os.path.join(cls.root, '2022', '1', 'st', 'clip' + MP4)} 0\n")

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)
        shutil.rmtree(cls.root, ignore_errors=True)

    def dataset(self, transform=None, **kw):
        return VideoDataset(data_paths=[self.video_csv, self.stills_csv], dataset_fpcs=[16, 2], fps=12,
                            frame_step=None, datasets_weights=[0.9, 0.1], transform=transform, **kw)

    def test_a_still_is_one_tubelet_of_real_frames_whatever_the_clip_sampling(self):
        transform = make_transforms(random_resize_aspect_ratio=(0.9, 1.1), random_resize_scale=(0.5, 1.0),
                                    crop_size=64, square="resize")
        for fractional, padding in ((True, "black"), (True, "loop"), (True, "cycle"), (False, "cycle")):
            with self.subTest(fractional=fractional, temporal_padding=padding):
                ds = self.dataset(transform, fractional_frame_step=fractional, temporal_padding=padding)
                torch.manual_seed(0)
                buffer, _, clip_indices = ds[1]
                clip = buffer[0]
                self.assertEqual(tuple(clip.shape), (3, 2, 64, 64))
                torch.testing.assert_close(clip[:, 1], clip[:, 0])
                self.assertEqual(clip_indices[0].tolist(), [0, 0])
                v = token_validity(torch.from_numpy(clip_indices[0])[None], 2, 4)
                self.assertEqual(tuple(v.shape), (1, 16, 1))           # 1 x 4 x 4 tokens: one temporal token
                self.assertTrue(bool(v.all()))
        raw = self.dataset()[1][0]
        self.assertEqual(tuple(raw.shape), (2, 30, 44, 3))
        np.testing.assert_array_equal(raw[1].numpy(), self.image)

    def test_video_rows_keep_their_exact_12_fps_indices_next_to_2_frame_stills(self):
        ds = self.dataset(fractional_frame_step=True, temporal_padding="black", random_clip_sampling=False)
        for n, native in ((200, 25.0), (200, 30.0), (12, 25.0)):
            with self.subTest(frames=n, fps=native):
                _, ci = ds._sample_from_vr(Reader(n, native), 16)
                (expected, n_real), = fs.clip_indices(n, 16, fs.native_step(native, 16, fps=12))
                want = np.where(np.arange(16) < n_real, expected, -1)
                self.assertEqual(ci[0].tolist(), want.tolist())
        ds.loadvideo_decord = lambda uri, fpc: ds._sample_from_vr(Reader(200, 25.0), fpc)
        video, still = ds[0], ds[1]
        self.assertEqual(len(video[2][0]), 16)
        self.assertEqual(len(still[2][0]), 2)
        self.assertAlmostEqual(np.asarray(ds.sample_weights)[1] / sum(ds.sample_weights), 0.1)


class TestMasksOnOneTemporalToken(unittest.TestCase):

    def collate(self, fpc, batch_size, steps, seed=0):
        torch.manual_seed(seed)
        collator = MaskCollator(MASKS, [16, 2], crop_size=224, patch_size=16, tubelet_size=2)
        out = []
        for _ in range(steps):
            masks = [g(batch_size) for g in collator.mask_generators[fpc]]
            out.append(masks)
        return out

    def test_spatial_only_masks_are_never_degenerate_and_keep_the_16_frame_fractions(self):
        kept = {}
        for fpc, tokens in ((2, 196), (16, 1568)):
            fractions = [[], []]
            for masks in self.collate(fpc, batch_size=8, steps=60):
                for m, (enc, pred) in enumerate(masks):
                    self.assertGreater(enc.shape[1], 0)
                    self.assertGreater(pred.shape[1], 0)
                    for e, p in zip(enc, pred):
                        self.assertLess(int(e.max()), tokens)
                        self.assertLess(int(p.max()), tokens)
                        self.assertFalse(set(e.tolist()) & set(p.tolist()))
                    fractions[m].append(enc.shape[1] / tokens)
            kept[fpc] = [float(np.mean(f)) for f in fractions]
        # The 16-frame masks span the whole clip in time: per frame they are the same spatial pattern, so the kept
        # (context) fraction of a 2-frame still matches the video's.
        for m in range(2):
            self.assertAlmostEqual(kept[2][m], kept[16][m], delta=0.05)
            self.assertGreater(kept[2][m], 0.05)
        self.assertGreater(kept[2][0], kept[2][1])   # the 8 small blocks hide less than the 2 large ones

    def test_a_context_of_one_token_collates(self):
        # A 1 x 2 token grid with a one-token block: context and target are one token each.
        g = _MaskGenerator(crop_size=(16, 32), num_frames=2, spatial_patch_size=(16, 16), temporal_patch_size=2,
                           spatial_pred_mask_scale=(0.5, 0.5), aspect_ratio=(1.0, 1.0), npred=1)
        enc, pred = g(3)
        self.assertEqual((tuple(enc.shape), tuple(pred.shape)), ((3, 1), (3, 1)))
        self.assertTrue(bool(((enc + pred) == 1).all()))

    def test_distance_weights_of_a_group_of_one_clip(self):
        (masks,) = self.collate(2, batch_size=1, steps=1)
        masks_enc, masks_pred = [[m[0] for m in masks]], [[m[1] for m in masks]]
        d = compute_mask_distance(masks_pred, masks_enc, 14, False)
        for dist, enc in zip(d[0], masks_enc[0]):
            self.assertEqual(tuple(dist.shape), tuple(enc.shape))  # [1, N_enc], not [N_enc]
        (masks,) = self.collate(2, batch_size=3, steps=1)
        for dist, (enc, _) in zip(compute_mask_distance([[m[1] for m in masks]], [[m[0] for m in masks]], 14,
                                                       False)[0], masks):
            self.assertEqual(tuple(dist.shape), tuple(enc.shape))


class TestMixedClipLengthsTrain(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        logging.disable(logging.INFO)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_videos_and_a_single_still_train_on_their_own_mask_tokens(self):
        crop, fpcs = 64, [4, 4, 2]               # two video manifests and the stills manifest
        torch.manual_seed(0)
        items = [([torch.randn(3, 4, crop, crop)], 0, [np.arange(4)]) for _ in range(3)]
        items.append(([torch.randn(3, 2, crop, crop)], 0, [np.zeros(2, dtype=np.int64)]))
        collator = MaskCollator(MASKS, fpcs, crop_size=crop, patch_size=16, tubelet_size=2)
        groups = collator(items)
        self.assertEqual([g[0][0][0].shape[2] for g in groups], [4, 2])
        fpc_order = list(collator.mask_generators)  # as app/vjepa_2_1/train.py
        self.assertEqual(fpc_order, [4, 2])
        clips = [g[0][0][0] for g in groups]
        masks_enc, masks_pred = [g[1] for g in groups], [g[2] for g in groups]
        encoder, predictor = init_video_model(
            torch.device("cpu"), model_name="vit_tiny", crop_size=crop, max_num_frames=max(fpcs), tubelet_size=2,
            pred_depth=4, pred_embed_dim=96, use_rope=True, use_mask_tokens=True,
            num_mask_tokens=len(MASKS) * len(fpcs), return_all_tokens=True, n_output_distillation=4,
            modality_embedding=True, img_temporal_dim_size=1, interpolate_rope=True, uniform_power=True)
        z = encoder(clips, masks_enc, training_mode=True)
        self.assertEqual(z[1][0].shape[0], 1)
        z_pred, z_context = predictor(z, masks_enc, masks_pred, mod="video",
                                      mask_indices=[fpc_order.index(c.shape[2]) for c in clips])
        for zp, mp in zip(z_pred[1], masks_pred[1]):
            self.assertEqual(tuple(zp.shape[:2]), tuple(mp.shape))
            self.assertLess(int(mp.max()), (crop // 16) ** 2)
        weights = compute_mask_distance(masks_pred, masks_enc, crop // 16, False)
        self.assertEqual(tuple(weights[1][0].shape), tuple(masks_enc[1][0].shape))
        loss = sum(zp.float().pow(2).mean() for group in z_pred for zp in group)
        loss = loss + sum(zc.float().pow(2).mean() / w.mean() for gc, gw in zip(z_context, weights)
                          for zc, w in zip(gc, gw))
        loss.backward()
        tokens = predictor.backbone.mask_tokens
        for i in range(len(tokens)):
            got = tokens[i].grad is not None and float(tokens[i].grad.abs().sum()) > 0
            self.assertEqual(got, i in (0, 1), i)  # token 0: 4-frame clips, token 1: the still


class TestStillsConfig(unittest.TestCase):

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        rs.main(self.fx.build_args())
        self.csv = os.path.join(self.fx.path("stills_v1"), sc.STILLS_CSV)
        self.family = self.fx.path("datasets_snippet_16f.yaml")
        with open(self.family, "w") as f:
            yaml.safe_dump({"datasets": ["/m/train_a.csv", "/m/train_b.csv"], "datasets_weights": [0.75, 0.25],
                            "dataset_fpcs": [16, 16]}, f)

    def snippet(self, *extra, name="snippet.yaml"):
        return rs.main(["snippet", "--stills-manifest", self.csv, "--share", "0.1", "--video-snippet", self.family,
                        "--out", self.fx.path(name), *extra])

    def test_still_frames_snippet(self):
        data = self.snippet("--still-frames", "2")
        self.assertEqual(data["dataset_fpcs"], [16, 16, 2])
        self.assertEqual(data["stills"]["frames"], 2)
        self.assertEqual(data["stills"]["vendors"], PASSED)
        self.assertEqual(sc.check_stills_config(data)["frames"], 2)
        with open(self.fx.path("snippet.yaml")) as f:
            self.assertEqual(yaml.safe_load(f), data)
        v2 = self.snippet(name="v2.yaml")       # without --still-frames: v2's keys, unchanged
        self.assertEqual(v2["dataset_fpcs"], [16, 16, 16])
        self.assertNotIn("frames", v2["stills"])
        self.assertEqual(sc.check_stills_config(v2)["frames"], 16)
        with self.assertRaises(SystemExit):
            self.snippet("--still-frames", "4", name="bad.yaml")

    def test_frames_must_be_one_tubelet_or_the_video_length_and_match_dataset_fpcs(self):
        data = self.snippet("--still-frames", "2")
        cases = {
            "tubelet size": {**data, "stills": {**data["stills"], "frames": 4}, "dataset_fpcs": [16, 16, 4]},
            "dataset_fpcs entry": {**data, "dataset_fpcs": [16, 16, 16]},
            "longest clip": {**data, "stills": {k: v for k, v in data["stills"].items() if k != "frames"}},
            "unknown keys": {**data, "stills": {**data["stills"], "fps": 12}},
        }
        for message, cfg in cases.items():
            with self.subTest(case=message), self.assertRaisesRegex(sc.StillsCheckError, message):
                sc.check_stills_config(cfg)
        self.assertEqual(sc.check_stills_config({**data, "tubelet_size": 2})["frames"], 2)
        record = sc.check_training_stills(data, self.fx.exclusion)
        self.assertEqual((record["frames"], record["datasets_index"]), (2, 2))
        self.assertEqual(sc.run_record_entry(data["stills"])["frames"], 2)
        self.assertNotIn("frames", sc.run_record_entry(self.snippet(name="v2.yaml")["stills"]))


if __name__ == "__main__":
    unittest.main()
