# tests/utils/test_eval_clip_preprocessing.py

"""`temporal_padding` and `square` (evals/clip_preprocessing.py) in the evaluation paths that feed clips to a frozen
encoder: the keys reach the loader and the transform of the frozen probe, the multi-clip probe's transforms, the hub
preprocessor and the RADAR token cache; the defaults read clips exactly as before; the token cache records the
settings, and RADAR's evaluation and validation refuse a cache read otherwise than the training cache, while caches
written before the record read as black and no square."""

import argparse
import copy
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
import yaml

from evals import clip_preprocessing as cp
from evals.radar_frozen import build_token_cache as btc
from src.datasets.radar_token_cache import TokenCache, TokenCacheWriter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MP4 = "." + "mp4"
H, W, SHORT_FRAMES = 24, 40, 5  # a wide, short video: both options change what is read


def write_video(path, frames=SHORT_FRAMES, height=H, width=W):
    import cv2

    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8, (width, height))
    for i in range(frames):
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, : width // 2] = 40 + 30 * i
        frame[:, width // 2:] = 200 - 20 * i
        writer.write(frame)
    writer.release()


class TestOptions(unittest.TestCase):

    def test_defaults_true_and_typos(self):
        self.assertEqual(cp.read(None), {"temporal_padding": "black", "square": None})
        self.assertEqual(cp.read({}), cp.DEFAULTS)
        self.assertEqual(cp.read({"square": True}), {"temporal_padding": "black", "square": "pad"})
        self.assertEqual(cp.read({"square": False, "temporal_padding": "cycle"}),
                         {"temporal_padding": "cycle", "square": None})
        for bad in ({"square": "stretch"}, {"temporal_padding": "Loop"}, {"temporal_padding": None}):
            with self.subTest(bad), self.assertRaises(ValueError):
                cp.read(bad)

    def test_only_non_default_values_join_a_fingerprint(self):
        self.assertEqual(cp.non_default(cp.read({})), {})
        self.assertEqual(cp.non_default(cp.read({"temporal_padding": "cycle", "square": "resize"})),
                         {"temporal_padding": "cycle", "square": "resize"})
        self.assertEqual(cp.non_default(cp.read({"square": "pad"})), {"square": "pad"})

    def test_a_record_without_the_keys_is_the_defaults_and_a_mismatch_is_refused(self):
        self.assertEqual(cp.check_same({"frames_per_clip": 16}, {}, "probe", "keys"), cp.DEFAULTS)
        retrain = {"square": "resize", "temporal_padding": "cycle"}
        cp.check_same(retrain, dict(retrain), "probe", "keys")
        for recorded, current in (({}, {"square": "resize"}), ({"temporal_padding": "cycle"}, {}),
                                  ({"square": "pad"}, {"square": "resize"})):
            with self.subTest(recorded=recorded, current=current), \
                    self.assertRaisesRegex(ValueError, "clip preprocessing"):
                cp.check_same(recorded, current, "The probe", "keys")


class TestFrozenProbeLoader(unittest.TestCase):
    """`evals/video_classification_frozen/eval.py` `make_dataloader` on a real short, wide video."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        path = os.path.join(cls.tmp, "videos", "v0" + MP4)
        write_video(path)
        cls.manifest = os.path.join(cls.tmp, "val.csv")
        with open(cls.manifest, "w") as f:
            f.write(f"{path} 1.0\n")

    def loader(self, training=False, views=1, **options):
        from evals.video_classification_frozen import eval as probe

        loader, _ = probe.make_dataloader(root_path=[self.manifest], batch_size=1, world_size=1, rank=0, img_size=16,
                                          frames_per_clip=4, frame_step=2, num_segments=1, training=training,
                                          num_workers=0, num_views_per_segment=views, **options)
        return loader.dataset

    def item(self, dataset, seed=0):
        np.random.seed(seed)
        torch.manual_seed(seed)
        return dataset.get_item_video(0)

    def test_defaults_read_exactly_as_before(self):
        implicit, explicit = self.item(self.loader()), self.item(self.loader(temporal_padding="black", square=None))
        self.assertEqual(self.loader().temporal_padding, "black")
        self.assertIsNone(self.loader().transform.square)
        self.assertTrue(torch.equal(implicit[0][0][0], explicit[0][0][0]))
        self.assertEqual([c.tolist() for c in implicit[2]], [c.tolist() for c in explicit[2]])
        self.assertIn(-1, implicit[2][0].tolist())  # 5 frames at step 2 cannot fill 4: black padding

    def test_the_keys_reach_the_loader_and_both_transforms(self):
        for training, views, cls_name in ((True, 1, "VideoTransform"), (False, 1, "VideoTransform"),
                                          (False, 2, "EvalVideoTransform")):
            with self.subTest(training=training, views=views):
                dataset = self.loader(training=training, views=views, temporal_padding="cycle", square="resize")
                self.assertEqual(dataset.temporal_padding, "cycle")
                self.assertEqual(type(dataset.transform).__name__, cls_name)
                self.assertEqual(dataset.transform.square, "resize")
        default, looped = self.item(self.loader()), self.item(self.loader(temporal_padding="cycle"))
        self.assertNotIn(-1, looped[2][0].tolist())
        squared = self.item(self.loader(square="resize"))
        self.assertFalse(torch.equal(default[0][0][0], squared[0][0][0]))


class TestOtherPaths(unittest.TestCase):

    def test_the_multi_view_probe_uses_the_shared_transforms(self):
        # The multi-view probe builds its clip transforms with the single-clip probe's `make_transforms`, which
        # takes `square`.
        from evals.video_classification_frozen import utils as shared
        from evals.video_classification_frozen_multi import eval as multi

        self.assertIs(multi.make_transforms, shared.make_transforms)
        self.assertEqual(shared.make_transforms(training=False, square="pad").square, "pad")

    def test_the_hub_preprocessor_passes_square(self):
        from evals.hub.preprocessor import vjepa2_preprocessor

        self.assertIsNone(vjepa2_preprocessor().square)
        self.assertEqual(vjepa2_preprocessor(square="resize").square, "resize")
        clip = np.random.default_rng(0).integers(0, 255, (4, 24, 40, 3), dtype=np.uint8)
        a, b = vjepa2_preprocessor(crop_size=16)(clip)[0], vjepa2_preprocessor(crop_size=16, square=None)(clip)[0]
        self.assertTrue(torch.equal(a, b))


GRID, DIM = (2, 2, 2), 4


class TestTokenCache(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_the_clip_reader_passes_both_keys_and_defaults_read_as_before(self):
        path = os.path.join(self.tmp, "videos", "v0" + MP4)
        write_video(path)
        data = {"frames_per_clip": 4, "frame_step": 2, "resolution": 16}
        default, explicit = btc.ClipReader([path], data), btc.ClipReader([path], {**data, "temporal_padding": "black",
                                                                                  "square": None})
        self.assertEqual((default.loader.temporal_padding, default.transform.square), ("black", None))
        a, b = default[0], explicit[0]
        self.assertTrue(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
        self.assertIn(-1, a[2].tolist())
        looped = btc.ClipReader([path], {**data, "temporal_padding": "cycle", "square": "resize"})
        self.assertEqual((looped.loader.temporal_padding, looped.transform.square), ("cycle", "resize"))
        _, clip, indices = looped[0]
        self.assertNotIn(-1, indices.tolist())
        self.assertFalse(torch.equal(clip, a[1]))

    def args(self, clips):
        return argparse.Namespace(clips=clips, split="train", out=os.path.join(self.tmp, "cache"), exclude=[], chunks=2,
                                  worker=0, workers=1, batch_size=4, num_workers=0, device="cpu")

    def config(self, **data):
        checkpoint = os.path.join(self.tmp, "encoder.pt")
        with open(checkpoint, "wb") as f:
            f.write(b"weights")
        return {"encoder": {"checkpoint": checkpoint, "module_name": "m", "pretrain_kwargs": {}},
                "data": {"frames_per_clip": 4, **data},
                "cache": {"token_grid": list(GRID), "embed_dim": DIM, "dtype": "float32", "use_bfloat16": False}}

    def test_provenance_records_the_keys_and_chunks_of_other_settings_do_not_merge(self):
        clips = os.path.join(self.tmp, "clips.csv")
        pd.DataFrame({"study_id": ["s0", "s1"], "clip_id": ["c-0", "c-1"], "split": "train"}).to_csv(clips, index=False)
        args = self.args(clips)
        # The defaults are not written (as for main's other options), so earlier caches keep their records; read
        # back, a missing key is the default.
        default = btc.provenance(self.config(), args, 2, 0)
        self.assertNotIn("temporal_padding", default["data"])
        self.assertNotIn("square", default["data"])
        self.assertEqual(btc.cache_preprocessing({"provenance": default}), {"temporal_padding": "black", "square": None})
        looped = btc.provenance(self.config(temporal_padding="cycle", square=True), args, 2, 0)
        self.assertEqual((looped["data"]["temporal_padding"], looped["data"]["square"]), ("cycle", "pad"))

        from tests.models.test_radar_token_cache_build import Encoder, Reader
        btc.encode(self.config(temporal_padding="cycle", square="resize"), args,
                   make_encoder=lambda config, device: Encoder(), make_reader=Reader)
        with self.assertRaisesRegex(ValueError, "other settings"):
            btc.merge(self.config(), args)
        btc.merge(self.config(temporal_padding="cycle", square="resize"), args)
        meta = TokenCache(args.out).meta
        self.assertEqual(btc.cache_preprocessing(meta), {"temporal_padding": "cycle", "square": "resize"})

    def test_caches_without_the_record_read_as_the_defaults(self):
        old = {"provenance": {"data": {"frames_per_clip": 16, "frame_step": 2}}}
        for meta in (old, {"provenance": {"synthetic": True}}, {}, None):
            self.assertEqual(btc.cache_preprocessing(meta), cp.DEFAULTS)
        new_default = {"provenance": {"data": {"temporal_padding": "black", "square": None}}}
        btc.check_same_preprocessing(new_default, old, "The cache")
        looped = {"provenance": {"data": {"temporal_padding": "cycle", "square": "resize"}}}
        with self.assertRaisesRegex(ValueError, "clip preprocessing"):
            btc.check_same_preprocessing(looped, old, "The evaluation token cache")
        with self.assertRaisesRegex(ValueError, "clip preprocessing"):
            btc.check_same_preprocessing(old, looped, "The evaluation token cache")


def copy_cache(source, target, provenance):
    """The clips of the token cache `source` written again to `target` with another provenance record."""
    cache = TokenCache(source)
    writer = TokenCacheWriter(target, cache.meta["token_grid"], cache.meta["embed_dim"], provenance=provenance)
    for clip_id in cache.files:
        writer.add(clip_id, cache.load(clip_id))
    writer.close()
    return target


class TestRadarConsumers(unittest.TestCase):
    """The zero-shot evaluation and the validation monitor refuse a cache read with other preprocessing than the
    training cache (the synthetic training cache has no record: black and no square)."""

    @classmethod
    def setUpClass(cls):
        from evals.radar_frozen import train as radar_train
        from tests.models.radar_synthetic import make_synthetic, synthetic_config
        from tests.models.test_radar_zero_shot_eval import PROMPTS

        cls.root = tempfile.mkdtemp()
        cls.paths = make_synthetic(os.path.join(cls.root, "data"))
        cls.config = synthetic_config(cls.paths)
        radar_train.train(cls.config, os.path.join(cls.root, "run"))
        cls.checkpoint = os.path.join(cls.root, "run", "latest.pt")
        cls.prompts = os.path.join(cls.root, "prompts.yaml")
        with open(cls.prompts, "w", encoding="utf-8") as f:
            yaml.safe_dump({"tasks": PROMPTS}, f, allow_unicode=True)
        studies = sorted(set(pd.read_csv(cls.paths["clips"], dtype=str).study_id))
        cls.labels = os.path.join(cls.root, "labels.csv")
        pd.DataFrame({"study_id": studies, "effusion": [i % 2 for i in range(len(studies))],
                      "lvef": [30 + 3 * i for i in range(len(studies))],
                      "av_grade": [i % 3 for i in range(len(studies))]}).to_csv(cls.labels, index=False)
        cls.looped = copy_cache(cls.paths["cache_dir"], os.path.join(cls.root, "looped"),
                                {"data": {"temporal_padding": "cycle", "square": None}})
        cls.recorded_default = copy_cache(cls.paths["cache_dir"], os.path.join(cls.root, "recorded"),
                                          {"data": {"temporal_padding": "black", "square": None}})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def evaluate(self, cache_dir, name):
        from evals.radar_frozen import zero_shot_eval as zs

        return zs.evaluate(config=copy.deepcopy(self.config), checkpoint=self.checkpoint, clips=self.paths["clips"],
                           labels=self.labels, out_dir=os.path.join(self.root, name), prompts=self.prompts,
                           split="train", cache_dir=cache_dir, samples=10, allow_training_studies=True)

    def test_zero_shot_refuses_another_preprocessing_and_reads_old_caches_as_the_defaults(self):
        with self.assertRaisesRegex(ValueError, "clip preprocessing"):
            self.evaluate(self.looped, "looped")
        self.assertFalse(os.path.exists(os.path.join(self.root, "looped", "metrics.json")))
        report = self.evaluate(self.recorded_default, "recorded")      # recorded defaults = no record
        self.assertIn("tasks", report)

    def test_the_validation_monitor_refuses_another_preprocessing(self):
        from evals.radar_frozen.val_monitor import Validator
        from src.models.radar.routing import DEFAULT_ROUTING, load_routing

        section = {"clips": self.paths["clips"], "captions": self.paths["captions"], "split": "train"}
        routing = load_routing(DEFAULT_ROUTING)
        with self.assertRaisesRegex(ValueError, "clip preprocessing"):
            Validator({**section, "cache_dir": self.looped}, self.config, routing, torch.device("cpu"))
        Validator({**section, "cache_dir": self.recorded_default}, self.config, routing, torch.device("cpu"))
        Validator(section, self.config, routing, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
