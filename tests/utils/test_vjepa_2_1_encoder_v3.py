# tests/utils/test_vjepa_2_1_encoder_v3.py

"""Encoder v3 (docs/encoder_v3.md): the shipped configs
`configs/train_2_1/vitb16/{pretrain,cooldown}-v3-scratch-od4-16f-12fps-viewbal-stills2f[-predtok].yaml`, and the
trainer on CPU (one gloo rank) with them shrunk to a vit_tiny:

- the configs: v3 = the v2 stills10 recipe except the data section; the predictor-conditioning arm differs from v3
  only by `model.predictor_conditioning`; each cooldown keeps its pretraining's data, masks and model;
- a run mixing 4-frame clips and 2-frame stills (one still per batch, a group of one) at 12 fps with fractional steps
  trains, passes its clip sampling to the loader and the monitor, and records it;
- the conditioned arm feeds the batch's [view, acquisition, kind] ids to the predictor, saves its vocabulary and
  labels checksum in every checkpoint and the run record, writes predictor_conditioning.json, and a resume or a
  cooldown that flips the setting, or reads a rebuilt labels table without `accept_new_labels`, is refused; without
  the option the checkpoint holds no conditioning key and no embedding;
- `loss.group_weighting: samples` weighs the clip-length groups by their clips (58/64 and 6/64), equals upstream bit
  for bit with one group, and is recorded; a batch of stills only uses the stills' mask token; the clip-length
  order is saved and a resume with reordered `dataset_fpcs` is refused."""

import ast
import copy
import glob
import inspect
import textwrap
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist

from app.vjepa_2_1 import check_checkpoint, train
from app.vjepa_2_1.utils import CLIP_LENGTHS_KEY, clip_group_weights, level_losses, masked_l1_loss
from app.vjepa_2_1.wrappers import PredictorMultiSeqWrapper
from src.datasets.utils import clip_conditioning as cc
from src.masks.utils import apply_masks
from src.datasets.utils.stills_check import StillsCheckError, check_stills_config
from tests.utils.test_vjepa_2_1_baseline import CONFIG_DIR, QuietLogs, flatten, shipped, trainer_on_cpu

V3 = "v3-scratch-od4-16f-12fps-viewbal-stills2f"
V2_STILLS = "v2-scratch-od4-16f-8fps-lr2e-4-stills10"
FAMILIES = 10
CROP, VIDEO_FRAMES = 64, 4


def differing(a, b):
    a, b = flatten(a), flatten(b)
    return {k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")}


class TestV3Configs(unittest.TestCase):

    def test_all_v3_configs(self):
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(CONFIG_DIR, "*-v3-*.yaml")))
        self.assertEqual(names, sorted(f"{s}-{V3}{arm}{length}.yaml" for s in ("pretrain", "cooldown")
                                       for arm in ("", "-predtok") for length in ("", "-40k", "-80k")))

    def test_v3_is_the_v2_stills_recipe_except_the_data(self):
        for stage in ("pretrain", "cooldown"):
            with self.subTest(stage=stage):
                v2, v3 = shipped(f"{stage}-{V2_STILLS}.yaml"), shipped(f"{stage}-{V3}.yaml")
                expected = {"folder", "meta.wandb_run_name", "data.datasets", "data.datasets_weights",
                            "data.dataset_fpcs", "data.stills.frames", "data.fps", "data.fractional_frame_step",
                            "loss.group_weighting"}
                expected.add("optimization.anneal_ckpt" if stage == "cooldown" else "optimization.epochs")
                self.assertEqual(differing(v2, v3), expected)
                data = v3["data"]
                self.assertEqual(data["dataset_fpcs"], [16] * FAMILIES + [2])
                self.assertEqual(len(data["datasets"]), FAMILIES + 1)
                self.assertEqual((data["fps"], data["fractional_frame_step"], data["temporal_padding"]),
                                 (12, True, "cycle"))
                self.assertEqual(data["stills"]["frames"], data["tubelet_size"])
                self.assertEqual(data["datasets"][-1], data["stills"]["manifest"])
                self.assertAlmostEqual(data["datasets_weights"][-1] / sum(data["datasets_weights"]), 0.1)
                self.assertEqual(v3["loss"]["group_weighting"], "samples")
                self.assertNotIn("group_weighting", v2["loss"])   # v2: upstream's `equal`
                opt = v3["optimization"]
                self.assertEqual(opt["ipe"] * opt["epochs"], 160_000 if stage == "pretrain" else 6_000)

    def test_the_conditioned_arm_differs_only_in_the_predictor_conditioning(self):
        for stage in ("pretrain", "cooldown"):
            with self.subTest(stage=stage):
                base, arm = shipped(f"{stage}-{V3}.yaml"), shipped(f"{stage}-{V3}-predtok.yaml")
                expected = {"folder", "meta.wandb_run_name", "model.predictor_conditioning.labels",
                            "model.predictor_conditioning.unknown_prob"}
                if stage == "cooldown":
                    expected.add("optimization.anneal_ckpt")
                self.assertEqual(differing(base, arm), expected)
                for key in ("seed", "load_checkpoint", "init_checkpoint"):          # same seed and start
                    self.assertEqual(arm["meta"][key], base["meta"][key])
                for section in ("data", "data_aug", "mask", "loss", "optimization"):  # same data, loss, steps
                    if section == "optimization":
                        self.assertEqual({k: v for k, v in arm[section].items() if k != "anneal_ckpt"},
                                         {k: v for k, v in base[section].items() if k != "anneal_ckpt"})
                    else:
                        self.assertEqual(arm[section], base[section], section)
                self.assertEqual(arm["model"]["predictor_conditioning"]["unknown_prob"], 0.3)
                self.assertTrue(arm["folder"].endswith("-predtok"))
                with self.assertRaisesRegex(cc.ConditioningError, "placeholder"):
                    cc.from_config(arm["model"]["predictor_conditioning"])

    def test_no_schedule_depends_on_the_planned_length(self):
        """The 160,000-update pretraining can stop at any checkpoint or be extended (raise `epochs`, resume) without
        a schedule jump: LR, weight decay and EMA are flat after an absolute warmup."""
        from app.vjepa_2_1.utils import init_opt

        for arm in ("", "-predtok"):
            opt = shipped(f"pretrain-{V3}{arm}.yaml")["optimization"]
            model = shipped(f"pretrain-{V3}{arm}.yaml")["model"]
            self.assertEqual(opt["lr"], opt["final_lr"])
            self.assertEqual(opt["weight_decay"], opt["final_weight_decay"])
            self.assertEqual(opt["ema"][0], opt["ema"][1])
            self.assertEqual((opt["warmup"] * opt["ipe"], model["lambda_start_iter"], model["lambda_end_iter"]),
                             (4_000, 2_000, 4_000))
        enc, pred = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        traces = []
        for epochs in (opt["epochs"], 2 * opt["epochs"]):
            optimizer, _, lr, wd = init_opt(
                is_anneal=False, encoder=enc, predictor=pred, iterations_per_epoch=opt["ipe"],
                start_lr=opt["start_lr"], ref_lr=opt["lr"], final_lr=opt["final_lr"], warmup=opt["warmup"],
                num_epochs=epochs, ipe_scale=opt["ipe_scale"], wd=opt["weight_decay"],
                final_wd=opt["final_weight_decay"])
            traces.append([(lr.step(), wd.step()) for _ in range(opt["ipe"] * opt["epochs"] + 1_000)])
        self.assertEqual(traces[0], traces[1])   # the same LR and WD at every update, past 160,000 too
        self.assertEqual(traces[0][-1], (opt["lr"], opt["weight_decay"]))

    def test_the_monitor_scores_the_encoders_only(self):
        from app.vjepa_2_1.monitor import FeatureMonitor

        self.assertEqual(list(inspect.signature(FeatureMonitor.evaluate).parameters),
                         ["self", "target_encoder", "encoder", "step"])

    def test_each_cooldown_continues_its_own_pretraining(self):
        for arm in ("", "-predtok"):
            with self.subTest(arm=arm):
                pre, cool = shipped(f"pretrain-{V3}{arm}.yaml"), shipped(f"cooldown-{V3}{arm}.yaml")
                self.assertEqual(cool["optimization"]["anneal_ckpt"], os.path.join(pre["folder"], "latest.pth.tar"))
                for section in ("data", "data_aug", "mask", "model"):
                    if section == "model":
                        keep = {k: v for k, v in pre["model"].items() if not k.startswith("lambda_")}
                        self.assertEqual({k: v for k, v in cool["model"].items() if not k.startswith("lambda_")},
                                         keep)
                    else:
                        self.assertEqual(cool[section], pre[section], section)

    def test_placeholders_only_and_the_stills_check_passes_once_filled(self):
        for name in glob.glob(os.path.join(CONFIG_DIR, "*-v3-*.yaml")):
            cfg = shipped(os.path.basename(name))
            self.assertEqual(cfg["meta"]["num_log_videos"], 0)
            self.assertTrue(cfg["meta"]["wandb_project"].startswith("your_"))
            for key, value in flatten(cfg).items():
                for v in value if isinstance(value, list) else [value]:
                    if isinstance(v, str) and v.startswith("/"):
                        self.assertTrue(v.startswith("/your_"), f"{key}: {v}")
        from tests.data.test_retrain_stills import PASSED, Fixture

        fx = Fixture()
        self.addCleanup(fx.close)
        data = shipped(f"pretrain-{V3}.yaml")["data"]
        with self.assertRaisesRegex(StillsCheckError, "placeholder"):
            check_stills_config(data)
        filled = {**data, "datasets": data["datasets"][:-1] + ["/s/stills.csv"],
                  "stills": {**data["stills"], "manifest": "/s/stills.csv", "vendors": PASSED}}
        self.assertEqual(check_stills_config(filled)["frames"], 2)
        with self.assertRaisesRegex(ValueError, "placeholder"):
            train.main(shipped(f"pretrain-{V3}-predtok.yaml"))   # W&B names are still placeholders


class TestV3FortyK(unittest.TestCase):
    suffix = "-40k"
    updates = 40_000

    def test_pretraining_matches_full_recipe(self):
        for arm in ("", "-predtok"):
            with self.subTest(arm=arm):
                full, short = shipped(f"pretrain-{V3}{arm}.yaml"), shipped(f"pretrain-{V3}{arm}{self.suffix}.yaml")
                self.assertEqual(differing(full, short), {"optimization.epochs", "meta.save_every_freq"})
                opt = short["optimization"]
                self.assertEqual(opt["ipe"] * opt["epochs"], self.updates)
                for epoch in (100, opt["epochs"]):
                    self.assertEqual(epoch % short["meta"]["save_every_freq"], 0)

    def test_schedules_match_full_run_prefix(self):
        from app.vjepa_2_1.utils import init_opt

        enc, pred = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        for arm in ("", "-predtok"):
            traces = []
            for name in (f"pretrain-{V3}{arm}.yaml", f"pretrain-{V3}{arm}{self.suffix}.yaml"):
                opt = shipped(name)["optimization"]
                _, _, lr, wd = init_opt(
                    is_anneal=False, encoder=enc, predictor=pred, iterations_per_epoch=opt["ipe"],
                    start_lr=opt["start_lr"], ref_lr=opt["lr"], final_lr=opt["final_lr"], warmup=opt["warmup"],
                    num_epochs=opt["epochs"], ipe_scale=opt["ipe_scale"], wd=opt["weight_decay"],
                    final_wd=opt["final_weight_decay"])
                ema = opt["ema"]
                n = opt["ipe"] * opt["epochs"] * opt["ipe_scale"]   # the trainer's EMA ramp
                traces.append([(lr.step(), wd.step(), ema[0] + i * (ema[1] - ema[0]) / n) for i in range(self.updates)])
            self.assertEqual(traces[0], traces[1])

    def test_arms_differ_only_in_the_predictor_conditioning(self):
        for stage in ("pretrain", "cooldown"):
            with self.subTest(stage=stage):
                base, arm = shipped(f"{stage}-{V3}{self.suffix}.yaml"), shipped(f"{stage}-{V3}-predtok{self.suffix}.yaml")
                expected = {"folder", "meta.wandb_run_name", "model.predictor_conditioning.labels",
                            "model.predictor_conditioning.unknown_prob"}
                if stage == "cooldown":
                    expected.add("optimization.anneal_ckpt")
                self.assertEqual(differing(base, arm), expected)

    def test_cooldown_uses_fixed_snapshot_and_own_folder(self):
        for arm in ("", "-predtok"):
            with self.subTest(arm=arm):
                pre = shipped(f"pretrain-{V3}{arm}{self.suffix}.yaml")
                cool, cool160 = shipped(f"cooldown-{V3}{arm}{self.suffix}.yaml"), shipped(f"cooldown-{V3}{arm}.yaml")
                self.assertEqual(differing(cool160, cool), {"folder", "meta.wandb_run_name", "optimization.anneal_ckpt",
                                                            "meta.save_every_freq"})
                last = pre["optimization"]["epochs"]
                self.assertEqual(cool["optimization"]["anneal_ckpt"], os.path.join(pre["folder"], f"e{last}.pth.tar"))
                self.assertEqual(cool["folder"], cool160["folder"] + self.suffix)
                self.assertEqual(cool["optimization"]["epochs"] * cool["optimization"]["ipe"], 6000)
                self.assertNotEqual(cool["meta"]["wandb_run_name"], cool160["meta"]["wandb_run_name"])
                self.assertEqual(cool["optimization"]["epochs"] % cool["meta"]["save_every_freq"], 0)
                for section in ("data", "data_aug", "mask"):
                    self.assertEqual(cool[section], pre[section], section)


class TestV3EightyK(TestV3FortyK):
    suffix = "-80k"
    updates = 80_000


class Mixed(torch.utils.data.Dataset):
    """Batches of 4 as the v3 loader yields them: three 4-frame video clips and one 2-frame still, each with its
    [view id, acquisition id, kind id] (or the manifest label 0 without the option). `stills_only_batch`: the second
    batch holds 4 stills."""

    def __init__(self, conditioned, stills_only_batch=False):
        self.conditioned, self.stills_only_batch = conditioned, stills_only_batch
        self.conditioning_summary = ({"version": cc.VERSION, "labels_sha256": "0" * 64, "labels_rows": 4,
                                      "manifests": [{"manifest_index": 0, "rows": 4, "labelled": 4,
                                                     "view_known": 3, "acquisition_known": 4, "stills": 1}]}
                                     if conditioned else None)

    def __len__(self):
        return 8

    def __getitem__(self, i):
        still = i % 4 == 3 or (self.stills_only_batch and i >= 4)
        frames = 2 if still else VIDEO_FRAMES
        ids = np.array([cc.UNKNOWN_VIEW, 2, 1] if still else [i % cc.NUM_VIEWS, 0, 0], dtype=np.int64)
        indices = np.zeros(2, dtype=np.int64) if still else np.arange(VIDEO_FRAMES)
        return [torch.randn(3, frames, CROP, CROP)], ids if self.conditioned else 0, [indices]


class TestV3Trainer(QuietLogs):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.store = tempfile.TemporaryDirectory()
        dist.init_process_group("gloo", init_method=f"file://{cls.store.name}/store", rank=0, world_size=1)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        cls.store.cleanup()
        super().tearDownClass()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.labels = os.path.join(self.tmp, "conditioning.csv")
        with open(self.labels, "w") as f:
            f.write("path,view,acquisition\n")
        self.loader_kwargs = []

    def config(self, name, folder, conditioned=None):
        """A shipped v3 config shrunk to CPU: vit_tiny, 64 px, 4-frame clips + 2-frame stills; W&B, the monitor,
        the exclusion list and the stills check (placeholders; tested on their own) off."""
        cfg = shipped(name)
        cfg["folder"] = os.path.join(self.tmp, folder)
        os.makedirs(cfg["folder"], exist_ok=True)
        cfg["meta"].update(wandb_project=None, wandb_entity=None, dtype="float32", save_every_freq=-1)
        cfg["model"].update(model_name="vit_tiny", pred_depth=4, pred_embed_dim=96, use_activation_checkpointing=False)
        if conditioned is False:
            cfg["model"].pop("predictor_conditioning", None)
        if "predictor_conditioning" in cfg["model"]:
            cfg["model"]["predictor_conditioning"]["labels"] = self.labels
        data = cfg["data"]
        data.update(crop_size=CROP, dataset_fpcs=[VIDEO_FRAMES] * FAMILIES + [2], batch_size=4, num_workers=0)
        data.pop("exclusion_list")
        data.pop("stills")
        cfg["diagnostics"]["monitor"]["enabled"] = False
        cfg["optimization"].update(ipe=2, epochs=1, warmup=0)
        if cfg["optimization"].get("anneal_ckpt"):
            cfg["optimization"]["anneal_ckpt"] = os.path.join(self.tmp, "pretrain", "latest.pth.tar")
        return cfg

    def fake_init_data(self, batch_size, collator, **kwargs):
        self.loader_kwargs.append(kwargs)
        ds = Mixed(conditioned=kwargs.get("conditioning_labels") is not None)
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, collate_fn=collator, drop_last=True)
        return loader, SimpleNamespace(set_epoch=lambda epoch: None)

    def run_trainer(self, cfg, dataset=None):
        init = self.fake_init_data
        if dataset is not None:
            def init(batch_size, collator, **kwargs):
                self.loader_kwargs.append(kwargs)
                loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=collator,
                                                     drop_last=True)
                return loader, SimpleNamespace(set_epoch=lambda epoch: None)
        with trainer_on_cpu(), mock.patch.object(train, "init_data", side_effect=init), \
                mock.patch("torch.cuda.max_memory_allocated", return_value=0):
            train.main(copy.deepcopy(cfg))

    def checkpoint(self, folder):
        return torch.load(os.path.join(self.tmp, folder, "latest.pth.tar"), map_location="cpu", weights_only=True)

    def record(self, folder):
        with open(os.path.join(self.tmp, folder, train.RUN_RECORD_FILE)) as f:
            return [json.loads(line) for line in f][-1]

    def test_v3_trains_mixed_clip_lengths_at_exact_12_fps(self):
        self.run_trainer(self.config(f"pretrain-{V3}.yaml", "pretrain"))
        kw = self.loader_kwargs[-1]
        self.assertEqual((kw["fps"], kw["fractional_frame_step"], kw["temporal_padding"]), (12, True, "cycle"))
        self.assertEqual(kw["dataset_fpcs"], [VIDEO_FRAMES] * FAMILIES + [2])
        self.assertAlmostEqual(kw["datasets_weights"][-1] / sum(kw["datasets_weights"]), 0.1)
        self.assertIsNone(kw["conditioning_labels"])
        ck = self.checkpoint("pretrain")
        self.assertNotIn(cc.CHECKPOINT_KEY, ck)
        self.assertFalse([k for k in ck["predictor"] if k.endswith(("view_embed", "acquisition_embed"))])
        self.assertEqual(ck["clip_sampling"], {"fps": 12, "fractional_frame_step": True})
        # 11 manifests x 2 masks; only the tokens of the two clip lengths (0: videos, 1: stills) are used.
        self.assertEqual(len([k for k in ck["predictor"] if ".mask_tokens." in k]), 2 * (FAMILIES + 1))
        self.assertEqual(ck[CLIP_LENGTHS_KEY], [VIDEO_FRAMES, 2])
        record = self.record("pretrain")
        self.assertEqual(record["loss_group_weighting"], "samples")
        self.assertEqual(record["clip_sampling"], {"fps": 12, "fractional_frame_step": True,
                                                   "temporal_padding": "cycle",
                                                   "dataset_fpcs": [VIDEO_FRAMES] * FAMILIES + [2]})
        self.assertIsNone(record["predictor_conditioning"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "pretrain", "predictor_conditioning.json")))

    def test_the_monitor_reads_clips_with_the_run_sampling(self):
        cfg = self.config(f"pretrain-{V3}.yaml", "monitor")
        clips = os.path.join(self.tmp, "monitor_clips.csv")
        with open(clips, "w") as f:
            f.write("a.mp4 0\nb.mp4 0\n")
        cfg["diagnostics"]["monitor"].update(enabled=True, clips=clips, labels=None)

        class Stop(Exception):
            pass

        with mock.patch.object(train, "FeatureMonitor", side_effect=Stop) as monitor, self.assertRaises(Stop):
            self.run_trainer(cfg)
        self.assertEqual((monitor.call_args.kwargs["fps"], monitor.call_args.kwargs["fractional_frame_step"],
                          monitor.call_args.kwargs["frames"]), (12, True, VIDEO_FRAMES))

    def test_conditioned_arm_trains_records_and_refuses_flipped_resumes_and_cooldowns(self):
        cfg = self.config(f"pretrain-{V3}-predtok.yaml", "pretrain")
        predictor_calls = []
        real = train.clip_conditioning.drop_to_unknown

        def spy(ids, prob, generator=None):
            self.assertIsNotNone(generator)    # the run's own generator, seeded from (seed, rank)
            predictor_calls.append((ids.clone(), prob))
            return real(ids, prob, generator)

        with mock.patch.object(train.clip_conditioning, "drop_to_unknown", side_effect=spy):
            self.run_trainer(cfg)
        self.assertEqual(self.loader_kwargs[-1]["conditioning_labels"], self.labels)
        # Per step, one call per clip length, with the batch's ids in collated order.
        self.assertEqual(len(predictor_calls), 2 * 2)
        self.assertEqual(predictor_calls[0][0][:, 1].tolist(), [0, 0, 0])
        self.assertEqual(predictor_calls[1][0].tolist(), [[cc.UNKNOWN_VIEW, 2, 1]])
        self.assertEqual(predictor_calls[0][1], 0.3)
        record = {**cc.vocabulary_record(0.3), "labels_sha256": cc.load_labels(self.labels)[2]}
        ck = self.checkpoint("pretrain")
        self.assertEqual(ck[cc.CHECKPOINT_KEY], record)
        self.assertIn("module.backbone.view_embed", ck["predictor"])
        self.assertGreater(float(ck["predictor"]["module.backbone.view_embed"].abs().sum()), 0.0)  # trained
        run = self.record("pretrain")["predictor_conditioning"]
        self.assertEqual((run["version"], run["views"], run["unknown_prob"]), (cc.VERSION, record["views"], 0.3))
        with open(os.path.join(self.tmp, "pretrain", "predictor_conditioning.json")) as f:
            self.assertEqual(json.load(f)["acquisitions"], record["acquisitions"])

        # A restart with the option flipped off is refused, and so is one with another drop probability.
        cfg["meta"]["load_checkpoint"] = True
        off = copy.deepcopy(cfg)
        off["model"].pop("predictor_conditioning")
        with self.assertRaisesRegex(cc.ConditioningError, "has it off"):
            self.run_trainer(off)
        other = copy.deepcopy(cfg)
        other["model"]["predictor_conditioning"]["unknown_prob"] = 0.5
        with self.assertRaisesRegex(cc.ConditioningError, "drop probability"):
            self.run_trainer(other)

        # Cooldowns: the conditioned one continues; the unconditioned one from this checkpoint is refused.
        self.run_trainer(self.config(f"cooldown-{V3}-predtok.yaml", "cooldown"))
        self.assertEqual(self.checkpoint("cooldown")[cc.CHECKPOINT_KEY], record)
        with self.assertRaisesRegex(cc.ConditioningError, "has it off"):
            self.run_trainer(self.config(f"cooldown-{V3}.yaml", "cooldown-off"))

        # A rebuilt labels table: refused unless accepted; the next epoch then runs.
        rebuilt = copy.deepcopy(cfg)
        rebuilt["model"]["predictor_conditioning"]["labels"] = os.path.join(self.tmp, "rebuilt.csv")
        with open(rebuilt["model"]["predictor_conditioning"]["labels"], "w") as f:
            f.write("path,view,acquisition\n/x.mp4,A4C,bmode\n")
        with self.assertRaisesRegex(cc.ConditioningError, "accept_new_labels"):
            self.run_trainer(rebuilt)
        rebuilt["model"]["predictor_conditioning"]["accept_new_labels"] = True
        rebuilt["optimization"]["epochs"] = 2
        self.run_trainer(rebuilt)
        self.assertEqual(self.checkpoint("pretrain")["epoch"], 2)

    def test_a_cooldown_cannot_switch_the_conditioning_on(self):
        self.run_trainer(self.config(f"pretrain-{V3}.yaml", "pretrain"))
        with self.assertRaisesRegex(cc.ConditioningError, "without model.predictor_conditioning"):
            self.run_trainer(self.config(f"cooldown-{V3}-predtok.yaml", "cooldown"))

    def test_a_batch_of_stills_only_uses_the_stills_mask_token(self):
        seen = []
        real = PredictorMultiSeqWrapper.forward

        def spy(module, x, masks_x, masks_y, mod="video", mask_indices=None, conditioning=None):
            seen.append((mask_indices, [len(xi[0]) for xi in x]))
            return real(module, x, masks_x, masks_y, mod=mod, mask_indices=mask_indices, conditioning=conditioning)

        with mock.patch.object(PredictorMultiSeqWrapper, "forward", spy):
            self.run_trainer(self.config(f"pretrain-{V3}.yaml", "pretrain"), dataset=Mixed(False, True))
        # Step 1: 3 videos and 1 still (tokens 0 and 1); step 2: 4 stills, one group, still token 1 (upstream: 0).
        self.assertEqual(seen, [([0, 1], [3, 1]), ([1], [4])])

    def test_the_loss_weights_the_groups_by_their_clips(self):
        calls = []
        real = train.clip_group_weights

        def spy(sizes, mode):
            calls.append((list(sizes), mode, real(sizes, mode)))
            return calls[-1][2]

        with mock.patch.object(train, "clip_group_weights", side_effect=spy):
            self.run_trainer(self.config(f"pretrain-{V3}.yaml", "pretrain"))
        self.assertEqual(calls[0], ([3, 1], "samples", [0.75, 0.25]))
        cfg = self.config(f"pretrain-{V3}.yaml", "bad")
        cfg["loss"]["group_weighting"] = "tokens"
        with self.assertRaisesRegex(ValueError, "group_weighting"):
            self.run_trainer(cfg)

    def test_a_resume_with_reordered_clip_lengths_is_refused(self):
        cfg = self.config(f"pretrain-{V3}.yaml", "pretrain")
        self.run_trainer(cfg)
        swapped = copy.deepcopy(cfg)
        swapped["data"]["dataset_fpcs"] = [2] + [VIDEO_FRAMES] * FAMILIES
        swapped["optimization"]["epochs"] = 2
        with self.assertRaisesRegex(ValueError, "keep the order"):
            self.run_trainer(swapped)

    def test_check_checkpoint_honours_the_fresh_conditioning_flag(self):
        self.run_trainer(self.config(f"pretrain-{V3}.yaml", "pretrain"))     # an unconditioned v3 checkpoint
        path = os.path.join(self.tmp, "pretrain", "latest.pth.tar")
        cfg = self.config(f"pretrain-{V3}-predtok.yaml", "check")
        report = check_checkpoint.check(cfg, path)
        self.assertIsNone(report["strict_load"])                   # the embeddings are missing from the source
        self.assertEqual(len(report["models"]["predictor"]["missing"]), 3)
        cfg["meta"]["init_predictor_conditioning_fresh"] = True
        report = check_checkpoint.check(cfg, path)
        self.assertEqual(report["strict_load"], "ok")
        self.assertTrue(report["ok"])
        swapped = copy.deepcopy(cfg)
        swapped["data"]["dataset_fpcs"] = [2] + [VIDEO_FRAMES] * FAMILIES
        self.assertIn("keep the order", check_checkpoint.check(swapped, path)["strict_load"])
        bad = self.config(f"pretrain-{V3}.yaml", "check-bad")
        bad["meta"]["init_predictor_conditioning_fresh"] = True
        with self.assertRaisesRegex(ValueError, "needs model.predictor_conditioning"):
            check_checkpoint.check(bad, path)
        bad = self.config(f"pretrain-{V3}.yaml", "check-empty")
        bad["model"]["predictor_conditioning"] = {}
        with self.assertRaises(cc.ConditioningError):
            check_checkpoint.check(bad, path)

    def test_batches_without_ids_are_refused(self):
        unlabelled = Mixed(conditioned=False)
        with self.assertRaisesRegex(RuntimeError, "no \\[B, 3\\]"):
            self.run_trainer(self.config(f"pretrain-{V3}-predtok.yaml", "pretrain"), dataset=unlabelled)

    def test_the_init_flag_needs_the_option(self):
        cfg = self.config(f"pretrain-{V3}.yaml", "pretrain")
        cfg["meta"]["init_predictor_conditioning_fresh"] = True
        with self.assertRaisesRegex(ValueError, "needs model.predictor_conditioning"):
            self.run_trainer(cfg)


class TestGroupWeighting(unittest.TestCase):
    """The trainer's `loss_fn` closure (run from its source, as tests/utils/test_vjepa_2_1_baseline.py does),
    check_checkpoint's copy and `level_losses` under `loss.group_weighting`."""

    @staticmethod
    def trainer_loss_fn(loss_exp=1.0):
        source = inspect.getsource(train)
        node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "loss_fn")
        namespace = {"torch": torch, "apply_masks": apply_masks, "masked_l1_loss": masked_l1_loss,
                     "loss_exp": loss_exp}
        exec(textwrap.dedent(ast.get_source_segment(source, node)), namespace)
        return namespace["loss_fn"]

    @staticmethod
    def group(batch, tokens, seed, width=8, sizes=(5, 7)):
        g = torch.Generator().manual_seed(seed)
        masks = [torch.stack([torch.randperm(tokens, generator=g)[:n] for _ in range(batch)]) for n in sizes]
        z = [torch.randn(batch, n, width, generator=g) for n in sizes]
        h = torch.randn(batch, tokens, width, generator=g)
        return z, h, masks, torch.ones(batch, tokens, 1)

    def test_weights(self):
        self.assertIsNone(clip_group_weights([64], "samples"))      # one group: the upstream path
        self.assertIsNone(clip_group_weights([58, 6], "equal"))
        self.assertEqual(clip_group_weights([58, 6], "samples"), [58 / 64, 6 / 64])
        with self.assertRaisesRegex(ValueError, "group_weighting"):
            clip_group_weights([58, 6], "tokens")

    def test_one_group_is_the_upstream_loss_bit_for_bit_and_two_groups_are_weighted(self):
        loss_fn = self.trainer_loss_fn()
        z, h, m, v = self.group(4, 16, 0)
        one = ([z], [h], [m])
        upstream = loss_fn(*one, cls_loss=False, d_weights=None, valid=[v])
        weighted = loss_fn(*one, cls_loss=False, d_weights=None, valid=[v],
                           group_weights=clip_group_weights([4], "samples"))
        self.assertTrue(torch.equal(upstream, weighted))
        videos, stills = self.group(58, 32, 1), self.group(6, 16, 2)
        args = ([videos[0], stills[0]], [videos[1], stills[1]], [videos[2], stills[2]])
        valid = [videos[3], stills[3]]
        per_group = [loss_fn([zi], [hi], [mi], cls_loss=False, d_weights=None, valid=[vi])
                     for zi, hi, mi, vi in zip(*args, valid)]
        equal = loss_fn(*args, cls_loss=False, d_weights=None, valid=valid)
        samples = loss_fn(*args, cls_loss=False, d_weights=None, valid=valid, group_weights=[58 / 64, 6 / 64])
        torch.testing.assert_close(equal, (per_group[0] + per_group[1]) / 2)
        torch.testing.assert_close(samples, 58 / 64 * per_group[0] + 6 / 64 * per_group[1])
        copy_ = check_checkpoint.loss_fn(*args, 1.0, cls_loss=False, d_weights=None, valid=valid,
                                         group_weights=[58 / 64, 6 / 64])
        self.assertTrue(torch.equal(copy_, samples))
        # The logged per-level losses average to the training loss under both settings.
        for weights, total in ((None, equal), ([58 / 64, 6 / 64], samples)):
            levels = level_losses(*args, valid, 4, 1.0, weights)
            self.assertAlmostEqual(sum(levels) / len(levels), float(total), places=5)


if __name__ == "__main__":
    unittest.main()
