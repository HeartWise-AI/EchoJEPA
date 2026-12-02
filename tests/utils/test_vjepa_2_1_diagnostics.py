# tests/utils/test_vjepa_2_1_diagnostics.py

"""The V-JEPA 2.1 trainer's optional `diagnostics` section, on CPU: the collapse guard, the
teacher/student metrics, `diagnostics.csv`, `run_record.jsonl`, and the v2 retrain configs."""

import csv
import glob
import hashlib
import json
import math
import os
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from app.vjepa_2_1 import train
from app.vjepa_2_1.utils import (
    CollapseGuard,
    feature_spread,
    file_fingerprint,
    level_losses,
    masked_l1_loss,
    relative_param_distance,
    run_record,
    teacher_student_diagnostics,
)
from src.datasets.utils.stills_check import StillsCheckError, check_stills_config
from src.masks.utils import apply_masks
from src.utils import wandb_logging
from tests.utils.test_vjepa_2_1_baseline import CONFIG_DIR, QuietLogs, flatten, trainer_on_cpu
from tests.utils.test_vjepa_2_1_wandb import FakeWandb, config, fake_init_data

GUARD = dict(start_step=100, max_clip_cosine=0.9, min_effective_rank=16, min_rank_frac_of_peak=0.5, patience=3)


class TestCollapseGuard(unittest.TestCase):

    def test_absent_or_disabled_means_no_guard(self):
        self.assertIsNone(CollapseGuard.from_config(None))
        self.assertIsNone(CollapseGuard.from_config({}))
        self.assertIsNone(CollapseGuard.from_config({**GUARD, "enabled": False}))
        self.assertIsInstance(CollapseGuard.from_config({**GUARD, "enabled": True}), CollapseGuard)

    def test_bad_settings_are_refused(self):
        for bad in ({"patience": 0}, {"max_clip_cosine": 1.5}, {"min_rank_frac_of_peak": 1.0},
                    {"min_effective_rank": 0}, {"start_step": -1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CollapseGuard(**{**GUARD, **bad})
        with self.assertRaisesRegex(ValueError, "at least one"):
            CollapseGuard(start_step=0, patience=1)
        with self.assertRaisesRegex(ValueError, "Unknown collapse_guard keys"):
            CollapseGuard.from_config({"enabled": True, "max_cosine": 0.9})

    def test_nothing_counts_before_start_step(self):
        guard = CollapseGuard(**GUARD)
        for step in range(0, 100, 10):
            self.assertIsNone(guard.update(step, 0.999, 1.0))
        self.assertEqual(guard.bad_checks, 0)

    def test_trips_after_patience_consecutive_bad_checks(self):
        guard = CollapseGuard(**GUARD)
        self.assertIsNone(guard.update(100, 0.95, 40.0))
        self.assertIsNone(guard.update(110, 0.95, 40.0))
        reason = guard.update(120, 0.95, 40.0)
        self.assertIn("3 consecutive bad checks from step 100 to step 120", reason)
        self.assertIn("clip_cosine 0.9500 > 0.9", reason)

    def test_a_good_check_resets_the_count(self):
        guard = CollapseGuard(**GUARD)
        guard.update(100, 0.95, 40.0)
        guard.update(110, 0.95, 40.0)
        self.assertIsNone(guard.update(120, 0.5, 40.0))
        self.assertEqual(guard.bad_checks, 0)
        self.assertIsNone(guard.update(130, 0.95, 40.0))
        self.assertIsNone(guard.update(140, 0.95, 40.0))

    def test_low_absolute_rank_trips(self):
        guard = CollapseGuard(**{**GUARD, "patience": 1})
        self.assertIn("effective_rank 10.00 < 16", guard.update(100, 0.4, 10.0))

    def test_a_fall_from_the_peak_trips(self):
        guard = CollapseGuard(**{**GUARD, "patience": 2})
        self.assertIsNone(guard.update(100, 0.4, 50.0))
        self.assertIsNone(guard.update(110, 0.4, 30.0))  # 0.6 of the peak: fine
        self.assertIsNone(guard.update(120, 0.4, 24.0))  # below 0.5 x 50: first bad check
        reason = guard.update(130, 0.4, 24.0)
        self.assertIn("0.5 x peak 50.00", reason)

    def test_non_finite_checks_neither_count_nor_reset(self):
        guard = CollapseGuard(**GUARD)
        guard.update(100, 0.95, 40.0)
        guard.update(110, float("nan"), 40.0)
        self.assertEqual(guard.bad_checks, 1)
        guard.update(120, 0.95, 40.0)
        self.assertIsNotNone(guard.update(130, 0.95, 40.0))


def _targets_and_predictions(levels=4, dim=8, batch=3, tokens=12, picked=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = [torch.randn(batch, tokens, levels * dim, generator=g)]
    masks = [[torch.stack([torch.randperm(tokens, generator=g)[:picked] for _ in range(batch)])]]
    z = [[torch.randn(batch, picked, levels * dim, generator=g)]]
    valid = [torch.ones(batch, tokens, 1)]
    valid[0][0, -4:] = 0.0  # padding at the end of the first clip
    return z, h, masks, valid


class TestTeacherStudentDiagnostics(unittest.TestCase):

    def training_loss(self, z, h, masks, valid, loss_exp=1.0):
        """The trainer's prediction loss (loss_fn without a class token)."""
        loss, n = 0.0, 0
        for zi, hi, mi, vi in zip(z, h, masks, valid):
            for zij, hij, vij in zip(zi, apply_masks(hi, mi, concat=False), apply_masks(vi, mi, concat=False)):
                loss += masked_l1_loss(zij, hij, loss_exp, valid=vij)
                n += 1
        return float(loss / n)

    def test_level_losses_average_to_the_training_loss(self):
        z, h, masks, valid = _targets_and_predictions()
        levels = level_losses(z, h, masks, valid, embed_dim=8, loss_exp=1.0)
        self.assertEqual(len(levels), 4)
        self.assertAlmostEqual(sum(levels) / 4, self.training_loss(z, h, masks, valid), places=5)

    def test_a_level_predicted_exactly_has_zero_loss(self):
        z, h, masks, valid = _targets_and_predictions()
        target = apply_masks(h[0], masks[0], concat=False)[0]
        z[0][0][..., 8:16] = target[..., 8:16]
        self.assertEqual(level_losses(z, h, masks, valid, embed_dim=8, loss_exp=1.0)[1], 0.0)

    def test_deepest_level_spread_and_level_losses_are_reported(self):
        z, h, masks, valid = _targets_and_predictions()
        out = teacher_student_diagnostics(z, h, masks, valid, embed_dim=8, loss_exp=1.0)
        expected = feature_spread([h[0][..., -8:]], valid)
        self.assertAlmostEqual(out["clip_cosine_last"], expected[0], places=6)
        self.assertAlmostEqual(out["effective_rank_last"], expected[1], places=5)
        self.assertEqual(sorted(k for k in out if k.startswith("loss_pred_level")),
                         [f"loss_pred_level{i}" for i in range(4)])

    def test_one_level_reports_no_level_losses(self):
        z, h, masks, valid = _targets_and_predictions(levels=1)
        out = teacher_student_diagnostics(z, h, masks, valid, embed_dim=8, loss_exp=1.0)
        self.assertFalse([k for k in out if k.startswith("loss_pred_level")])
        self.assertAlmostEqual(out["clip_cosine_last"], feature_spread(h, valid)[0], places=6)

    def test_tokens_alike_within_a_clip_have_no_token_spread(self):
        z, h, masks, valid = _targets_and_predictions(levels=1)
        h = [h[0][:, :1].expand_as(h[0]).contiguous()]  # every token of a clip is its first token
        out = teacher_student_diagnostics(z, h, masks, valid, embed_dim=8, loss_exp=1.0)
        self.assertAlmostEqual(out["target_token_std"], 0.0, places=6)
        self.assertGreater(out["clip_cosine_last"], -1.0)  # clips still differ

    def test_padding_tokens_are_left_out_of_the_token_spread(self):
        z, h, masks, valid = _targets_and_predictions(levels=1)
        reference = teacher_student_diagnostics(z, h, masks, valid, embed_dim=8, loss_exp=1.0)["target_token_std"]
        h[0][0, -4:] = 1000.0  # the padded tokens of the first clip
        self.assertAlmostEqual(
            teacher_student_diagnostics(z, h, masks, valid, embed_dim=8, loss_exp=1.0)["target_token_std"],
            reference, places=5)

    def test_a_predictor_that_outputs_a_constant_has_no_spread(self):
        z, h, masks, valid = _targets_and_predictions(levels=1)
        z = [[torch.zeros_like(z[0][0])]]
        out = teacher_student_diagnostics(z, h, masks, valid, embed_dim=8, loss_exp=1.0)
        self.assertEqual(out["pred_target_std_ratio"], 0.0)

    def test_relative_param_distance(self):
        a = [torch.ones(3), torch.ones(2, 2)]
        self.assertEqual(relative_param_distance(a, [t.clone() for t in a]), 0.0)
        b = [torch.full((3,), 2.0), torch.full((2, 2), 2.0)]  # |a - b| = 7 ** 0.5, |b| = 2 * 7 ** 0.5
        self.assertAlmostEqual(relative_param_distance(a, b), 0.5, places=6)


class TestRunRecord(unittest.TestCase):

    def test_manifests_are_fingerprinted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train.csv")
            with open(path, "w") as f:
                f.write("a.mp4 0\n")
            record = run_record({"data": {"datasets": [path, os.path.join(tmp, "missing.csv")]}}, tmp)
        self.assertEqual(record["manifests"][0]["sha256"], hashlib.sha256(b"a.mp4 0\n").hexdigest())
        self.assertEqual(record["manifests"][0]["bytes"], 8)
        self.assertFalse(record["manifests"][1]["exists"])
        self.assertEqual(record["git_commit"], "unknown")  # tmp is not a git checkout
        self.assertEqual(len(record["config_sha256"]), 64)

    def test_monitor_files_are_fingerprinted_when_the_monitor_is_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            clips, labels = os.path.join(tmp, "monitor_clips.csv"), os.path.join(tmp, "monitor_labels.csv")
            for path, text in ((clips, b"a.mp4 0\n"), (labels, b"path,split,ef,view\n")):
                with open(path, "wb") as f:
                    f.write(text)
            monitor = {"enabled": True, "clips": clips, "labels": labels}
            record = run_record({"diagnostics": {"monitor": monitor}}, tmp)
            self.assertEqual(record["monitor"]["clips"]["sha256"], hashlib.sha256(b"a.mp4 0\n").hexdigest())
            self.assertEqual(record["monitor"]["labels"]["sha256"],
                             hashlib.sha256(b"path,split,ef,view\n").hexdigest())
            no_labels = run_record({"diagnostics": {"monitor": {"clips": clips, "labels": None}}}, tmp)["monitor"]
            self.assertTrue(no_labels["clips"]["exists"])
            self.assertIsNone(no_labels["labels"])
            off = run_record({"diagnostics": {"monitor": {**monitor, "enabled": False}}}, tmp)
            self.assertIsNone(off["monitor"])
            self.assertIsNone(run_record({}, tmp)["monitor"])

    def test_the_colour_fix_setting_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            exceptions = os.path.join(tmp, "exceptions.txt")
            with open(exceptions, "w") as f:
                f.write("2009/1/a/0001.mp4\n")
            env = {"ECHOJEPA_YBR_EXCEPTIONS": exceptions}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("ECHOJEPA_LEGACY_YBR_FIX", None)
                default = run_record({}, tmp)["colour_fix"]
            with mock.patch.dict(os.environ, {**env, "ECHOJEPA_LEGACY_YBR_FIX": "0"}):
                off = run_record({}, tmp)["colour_fix"]
        self.assertEqual((default["ECHOJEPA_LEGACY_YBR_FIX"], default["enabled"]), (None, True))
        self.assertEqual((off["ECHOJEPA_LEGACY_YBR_FIX"], off["enabled"]), ("0", False))
        self.assertEqual(default["exceptions"]["sha256"], hashlib.sha256(b"2009/1/a/0001.mp4\n").hexdigest())

    def test_the_repository_commit_is_read(self):
        record = run_record({}, train.REPO_DIR)
        self.assertRegex(record["git_commit"], r"^([0-9a-f]{40}|unknown)$")

    def test_a_directory_is_not_a_manifest_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(file_fingerprint(tmp)["exists"])


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


class TestTrainerDiagnostics(QuietLogs):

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
        self.folder = os.path.join(tmp.name, "pretrain")
        self.wandb = FakeWandb()

    def run_trainer(self, cfg):
        os.makedirs(cfg["folder"], exist_ok=True)
        with trainer_on_cpu(), mock.patch.object(train, "init_data", side_effect=fake_init_data), \
                mock.patch.object(wandb_logging, "wandb", self.wandb), \
                mock.patch("torch.cuda.max_memory_allocated", return_value=0):
            train.main(cfg)
        return self.wandb.runs[-1] if self.wandb.runs else None

    def cfg(self, wandb=False, epochs=1, ipe=2, **diagnostics):
        cfg = config(self.folder, epochs=epochs, wandb=wandb)
        cfg["optimization"]["ipe"] = ipe
        if diagnostics:
            cfg["diagnostics"] = diagnostics
        return cfg

    def test_without_the_section_nothing_changes(self):
        with mock.patch.object(train, "feature_spread", wraps=train.feature_spread) as spread, \
                mock.patch.object(train, "teacher_student_diagnostics") as extra:
            self.run_trainer(self.cfg())
        spread.assert_not_called()  # computed only for W&B, which is off
        extra.assert_not_called()
        self.assertEqual(sorted(os.listdir(self.folder)), ["latest.pth.tar", "log_r0.csv"])

    def test_local_log_without_wandb(self):
        self.run_trainer(self.cfg(local_log=True))
        self.assertEqual(self.wandb.calls, [])
        rows = read_csv(os.path.join(self.folder, train.DIAGNOSTICS_FILE))
        self.assertEqual([int(r["step"]) for r in rows], [0, 1])
        self.assertEqual(list(rows[0])[3:], list(train.DIAGNOSTIC_COLUMNS))
        for r in rows:
            for key in ("loss", "loss_pred", "clip_cosine", "effective_rank", "clip_cosine_last",
                        "target_token_std", "pred_target_std_ratio", "student_teacher_rel_dist", "lr"):
                self.assertTrue(math.isfinite(float(r[key])), key)
            self.assertEqual(r["loss_pred_level0"], "nan")  # one level only
        # The upstream per-rank log keeps its columns.
        self.assertEqual(list(read_csv(os.path.join(self.folder, "log_r0.csv"))[0]),
                         ["epoch", "itr", "loss", "iter-time(ms)", "gpu-time(ms)", "dataload-time(ms)"])

    def test_a_restart_appends_to_the_diagnostics(self):
        self.run_trainer(self.cfg(local_log=True, epochs=1))
        self.run_trainer(self.cfg(local_log=True, epochs=2))
        rows = read_csv(os.path.join(self.folder, train.DIAGNOSTICS_FILE))
        self.assertEqual([int(r["step"]) for r in rows], [0, 1, 2, 3])

    def test_four_levels_log_each_level_to_wandb_and_csv(self):
        cfg = self.cfg(wandb=True, local_log=True)
        cfg["model"]["n_output_distillation"] = 4
        run = self.run_trainer(cfg)
        logged = [p for p in run.logged if "train/loss" in p]
        self.assertEqual(len(logged), 2)
        for p in logged:
            levels = [p[f"train/loss_pred_level{i}"] for i in range(4)]
            self.assertAlmostEqual(sum(levels) / 4, p["train/loss_pred"], places=4)
            for key in ("features/clip_cosine_last", "features/effective_rank_last", "features/target_token_std",
                        "features/pred_target_std_ratio", "optimization/student_teacher_rel_dist"):
                self.assertTrue(math.isfinite(p[key]), key)
        rows = read_csv(os.path.join(self.folder, train.DIAGNOSTICS_FILE))
        self.assertTrue(all(math.isfinite(float(r["loss_pred_level3"])) for r in rows))

    def test_wandb_alone_logs_only_the_upstream_keys(self):
        run = self.run_trainer(self.cfg(wandb=True))
        keys = {k for p in run.logged for k in p}
        self.assertIn("features/effective_rank", keys)
        self.assertFalse({k for k in keys if k.endswith("_last") or "level" in k or "rel_dist" in k})

    def collapsing(self, cfg):
        """Run with the deepest-level metrics forced to a collapsed state."""
        real = train.teacher_student_diagnostics

        def collapsed(*args, **kwargs):
            return {**real(*args, **kwargs), "clip_cosine_last": 0.99, "effective_rank_last": 0.5}

        with mock.patch.object(train, "teacher_student_diagnostics", side_effect=collapsed), \
                mock.patch.object(train, "log_freq", 1):
            return self.run_trainer(cfg)

    def test_the_guard_stops_a_collapsed_run_and_keeps_it_stopped(self):
        guard = dict(enabled=True, start_step=1, max_clip_cosine=0.9, patience=2)
        cfg = self.cfg(wandb=True, epochs=3, ipe=4, local_log=True, collapse_guard=guard)
        run = self.collapsing(cfg)

        with open(os.path.join(self.folder, train.COLLAPSE_STOP_FILE)) as f:
            stop = json.load(f)
        self.assertEqual(stop["step"], 2)  # bad checks at steps 1 and 2; step 0 is before start_step
        self.assertIn("2 consecutive bad checks from step 1 to step 2", stop["reason"])
        self.assertEqual(stop["thresholds"]["max_clip_cosine"], 0.9)
        saved = torch.load(os.path.join(self.folder, train.COLLAPSE_STOP_CHECKPOINT), map_location="cpu",
                           weights_only=False)
        self.assertEqual(saved["collapse_stop"]["reason"], stop["reason"])
        self.assertEqual((saved["epoch"], saved["itr"]), (0, 2))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "latest.pth.tar")))  # stopped mid-epoch 1

        rows = read_csv(os.path.join(self.folder, train.DIAGNOSTICS_FILE))
        self.assertEqual([r["collapse_bad_checks"] for r in rows], ["0", "1", "2"])
        self.assertTrue(run.finished)
        self.assertTrue([p for p in run.logged if p.get("diagnostics/collapse_stop") == 1])

        with self.assertRaisesRegex(RuntimeError, "stopped for representation collapse"):
            self.run_trainer(cfg)

    def test_the_guard_lets_a_healthy_run_finish(self):
        guard = dict(enabled=True, start_step=0, max_clip_cosine=0.999999, patience=1)
        self.run_trainer(self.cfg(epochs=2, collapse_guard=guard))
        self.assertTrue(os.path.exists(os.path.join(self.folder, "latest.pth.tar")))
        self.assertFalse(os.path.exists(os.path.join(self.folder, train.COLLAPSE_STOP_FILE)))

    def test_run_record_is_appended_at_each_start_and_saved_in_checkpoints(self):
        self.run_trainer(self.cfg(run_record=True, epochs=1))
        self.run_trainer(self.cfg(run_record=True, epochs=2))
        with open(os.path.join(self.folder, train.RUN_RECORD_FILE)) as f:
            records = [json.loads(line) for line in f]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["manifests"][0]["path"], "/your_manifests/train.csv")
        saved = torch.load(os.path.join(self.folder, "latest.pth.tar"), map_location="cpu", weights_only=False)
        self.assertEqual(saved["run_record"], records[1])

    def stills_cfg(self):
        """A run on a video manifest plus a stills manifest built by data/retrain_stills.py (synthetic files)."""
        from tests.data.test_retrain_stills import PASSED, Fixture  # puts data/ on the path

        import retrain_stills

        fx = Fixture()
        self.addCleanup(fx.close)
        retrain_stills.main(fx.build_args())
        stills = os.path.join(fx.path("stills_v1"), "stills.csv")
        video = fx.path("train_clean.csv")  # the fixture's own video manifest names excluded patients
        with open(fx.video) as f, open(video, "w") as out:
            out.writelines(line for line in f if "/101/" in line or "/106/" in line)
        cfg = self.cfg(run_record=True)
        cfg["data"].update(datasets=[video, stills], datasets_weights=[0.9, 0.1], dataset_fpcs=[4, 4],
                           exclusion_list=fx.exclusion,
                           stills={"manifest": stills, "share": 0.1, "vendors": PASSED})
        return cfg, fx

    def test_a_stills_run_checks_and_records_its_stills(self):
        cfg, _ = self.stills_cfg()
        self.run_trainer(cfg)
        with open(os.path.join(self.folder, "stills_check.json")) as f:
            check = json.load(f)
        self.assertEqual((check["stills"], check["share"], check["datasets_index"]), (3, 0.1, 1))
        with open(os.path.join(self.folder, train.RUN_RECORD_FILE)) as f:
            record = json.loads(f.readline())
        self.assertEqual(record["stills"]["share"], 0.1)
        self.assertEqual(record["stills"]["stills"], 3)
        self.assertEqual(record["stills"]["manifest_json_sha256"], check["manifest_json_sha256"])
        # Two manifests: the predictor holds len(mask) x 2 mask tokens; the cooldown builds the same model.
        saved = torch.load(os.path.join(self.folder, "latest.pth.tar"), map_location="cpu", weights_only=False)
        tokens = [k for k in saved["predictor"] if ".mask_tokens." in k]
        self.assertEqual(len(tokens), len(cfg["mask"]) * 2)

    def test_stills_that_fail_their_checks_stop_the_run(self):
        from src.datasets.utils.stills_check import StillsCheckError

        cfg, fx = self.stills_cfg()
        bad = {**cfg["data"]["stills"], "share": 0.2}
        with self.assertRaisesRegex(StillsCheckError, "share"):
            self.run_trainer({**cfg, "data": {**cfg["data"], "stills": bad}})
        without = {k: v for k, v in cfg["data"].items() if k != "stills"}
        with self.assertRaisesRegex(StillsCheckError, "image rows"):
            self.run_trainer({**cfg, "data": without})
        with open(cfg["data"]["datasets"][1], "a") as f:  # an edited stills manifest
            f.write(f"{fx.media}/2022/101/st1/extra.png 0\n")
        with self.assertRaisesRegex(StillsCheckError, "changed after it was built"):
            self.run_trainer(cfg)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "latest.pth.tar")))

    def test_placeholder_wandb_names_are_refused(self):
        cfg = self.cfg(wandb=True)
        cfg["meta"]["wandb_project"] = "your_private_wandb_project"
        with self.assertRaisesRegex(ValueError, "placeholder"):
            self.run_trainer(cfg)

    def test_unknown_diagnostics_keys_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown diagnostics keys"):
            self.run_trainer(self.cfg(local_logs=True))

    def test_an_exclusion_list_with_image_ranks_is_refused(self):
        # Image ranks read `img_data.datasets`, so the exclusion check would not read the video manifests there.
        cfg = self.cfg()
        cfg["data"]["exclusion_list"] = os.path.join(self.folder, "exclusion_patients.csv")
        cfg["img_data"] = {"datasets": [os.path.join(self.folder, "images.csv")], "batch_size": 1}
        with self.assertRaisesRegex(NotImplementedError, "exclusion_list does not support image ranks"):
            self.run_trainer(cfg)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "latest.pth.tar")))


def v2(name):
    import yaml

    with open(os.path.join(CONFIG_DIR, name)) as f:
        return yaml.safe_load(f)


def differing(a, b):
    a, b = flatten(a), flatten(b)
    return {k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")}


class TestRetrainConfigs(unittest.TestCase):
    """configs/train_2_1/vitb16/{pretrain,cooldown}-v2-*.yaml."""

    LRS = {"4.4e-5": 4.375e-5, "1e-4": 1e-4, "2e-4": 2e-4, "4.4e-4": 4.375e-4}
    # The production recipe (n_output_distillation 1, warmup ~15%) on the v2 data and preprocessing.
    CONTROL = "pretrain-v2-scratch-od1-16f-8fps-lr4.4e-5.yaml"
    # The first arm with de-identified stills; its video-only twin stays as the control.
    STILLS = "-stills10"
    STILLS_ARM = "pretrain-v2-scratch-od4-16f-8fps-lr2e-4-stills10.yaml"
    # A `-2gpu` copy runs the same arm on 2 GPUs x 128 instead of 4 x 64 (the layout the stills arm used).
    TWO_GPU = "-2gpu"

    def pretrain_names(self):
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(CONFIG_DIR, "pretrain-v2-*.yaml"))
                       if not p.endswith(f"{self.TWO_GPU}.yaml"))
        self.assertEqual(len(names), 13)  # 12 video-only arms + the first arm with stills
        return names

    def two_gpu_names(self):
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(CONFIG_DIR, f"*-v2-*{self.TWO_GPU}.yaml")))
        self.assertEqual(names, sorted(self.STILLS_ARM.replace("pretrain-", f"{stage}-", 1).replace(
            ".yaml", f"{self.TWO_GPU}.yaml") for stage in ("pretrain", "cooldown")))
        return names

    def test_every_pretraining_has_its_cooldown(self):
        for name in self.pretrain_names():
            with self.subTest(config=name):
                pretrain, cooldown = v2(name), v2(name.replace("pretrain-", "cooldown-", 1))
                self.assertEqual(cooldown["optimization"]["anneal_ckpt"],
                                 os.path.join(pretrain["folder"], "latest.pth.tar"))
                self.assertEqual(cooldown["optimization"]["start_lr"], pretrain["optimization"]["lr"])
                self.assertEqual(cooldown["optimization"]["lr"], pretrain["optimization"]["lr"])
                for section in ("data", "data_aug", "mask"):
                    self.assertEqual(cooldown[section], pretrain[section], section)
                self.assertEqual(cooldown["model"]["n_output_distillation"], pretrain["model"]["n_output_distillation"])
                self.assertIsNone(cooldown["meta"]["init_checkpoint"])
                self.assertEqual(cooldown["diagnostics"]["collapse_guard"]["start_step"], 0)

    def test_budget_and_schedules(self):
        for name in self.pretrain_names():
            with self.subTest(config=name):
                cfg = v2(name)
                opt, model = cfg["optimization"], cfg["model"]
                self.assertEqual(opt["ipe"] * opt["epochs"], 40_000)
                # The control arm keeps the production warmup share (~15%).
                self.assertEqual(opt["ipe"] * opt["warmup"], 6_000 if name == self.CONTROL else 4_000)
                self.assertEqual((model["lambda_start_iter"], model["lambda_end_iter"]), (2_000, 4_000))
                self.assertEqual(opt["final_lr"], opt["lr"])
                self.assertEqual(self.LRS[name.split("-lr")[1][:-len(".yaml")].removesuffix(self.STILLS)], opt["lr"])
                self.assertIsInstance(opt["lr"], float)
                self.assertEqual(cfg["data"]["batch_size"] * cfg["tasks_per_node"], 256)
                cooldown = v2(name.replace("pretrain-", "cooldown-", 1))["optimization"]
                self.assertEqual(cooldown["ipe"] * cooldown["epochs"], 6_000)
                self.assertEqual(cooldown["final_lr"], 1e-6)

    def test_initialisation_and_distillation_levels(self):
        for name in self.pretrain_names():
            with self.subTest(config=name):
                cfg = v2(name)
                if "-scratch-od4-" in name:
                    self.assertIsNone(cfg["meta"]["init_checkpoint"])
                    self.assertEqual(cfg["model"]["n_output_distillation"], 4)
                elif name == self.CONTROL:
                    self.assertIsNone(cfg["meta"]["init_checkpoint"])
                    self.assertEqual(cfg["model"]["n_output_distillation"], 1)  # the production recipe
                else:
                    self.assertIn("-continued-od1-", name)
                    self.assertEqual(os.path.basename(cfg["meta"]["init_checkpoint"]),
                                     "vjepa2_1_vitb_mimic_pt169_c60.pt")
                    self.assertEqual(cfg["model"]["n_output_distillation"], 1)  # the checkpoint's predictor

    def test_lr_arms_differ_only_in_lr_and_names(self):
        for init in ("scratch-od4", "continued-od1"):
            base = v2(f"pretrain-v2-{init}-16f-8fps-lr2e-4.yaml")
            for tag in self.LRS:
                with self.subTest(init=init, lr=tag):
                    self.assertLessEqual(
                        differing(base, v2(f"pretrain-v2-{init}-16f-8fps-lr{tag}.yaml")),
                        {"folder", "meta.wandb_run_name", "optimization.lr", "optimization.final_lr"})

    def test_control_arm_differs_from_scratch_od4_only_in_the_recipe(self):
        base, control = v2("pretrain-v2-scratch-od4-16f-8fps-lr4.4e-5.yaml"), v2(self.CONTROL)
        self.assertEqual(differing(base, control), {"folder", "meta.wandb_run_name", "model.n_output_distillation",
                                                     "optimization.warmup"})
        opt = control["optimization"]
        self.assertAlmostEqual(opt["warmup"] / opt["epochs"], 0.148, delta=0.005)  # the production warmup share
        self.assertEqual((opt["lr"], opt["final_lr"], opt["start_lr"]), (4.375e-5, 4.375e-5, 1e-5))
        cool_base = v2("cooldown-v2-scratch-od4-16f-8fps-lr4.4e-5.yaml")
        cool = v2(self.CONTROL.replace("pretrain-", "cooldown-", 1))
        self.assertEqual(differing(cool_base, cool), {"folder", "meta.wandb_run_name", "model.n_output_distillation",
                                                      "optimization.anneal_ckpt"})

    def test_temporal_arms_differ_only_in_frames_and_fps(self):
        base = v2("pretrain-v2-scratch-od4-16f-8fps-lr2e-4.yaml")
        for name, frames, fps in (("16f-12fps", 16, 12), ("32f-25fps", 32, 25), ("32f-12fps", 32, 12)):
            with self.subTest(arm=name):
                cfg = v2(f"pretrain-v2-scratch-od4-{name}-lr2e-4.yaml")
                self.assertLessEqual(differing(base, cfg),
                                     {"folder", "meta.wandb_run_name", "data.dataset_fpcs", "data.fps"})
                self.assertEqual((cfg["data"]["dataset_fpcs"], cfg["data"]["fps"]), ([frames], fps))

    def test_stills_arm_differs_from_its_video_only_twin_only_in_the_data_and_names(self):
        for stage in ("pretrain", "cooldown"):
            with self.subTest(stage=stage):
                base = v2(f"{stage}-v2-scratch-od4-16f-8fps-lr2e-4.yaml")
                cfg = v2(self.STILLS_ARM.replace("pretrain-", f"{stage}-", 1))
                expected = {"folder", "meta.wandb_run_name", "data.datasets", "data.datasets_weights",
                            "data.dataset_fpcs", "data.stills.manifest", "data.stills.share", "data.stills.vendors"}
                if stage == "cooldown":
                    expected.add("optimization.anneal_ckpt")
                self.assertEqual(differing(base, cfg), expected)
                data = cfg["data"]
                self.assertEqual(data["dataset_fpcs"], [16, 16])
                self.assertEqual(data["datasets"][1], data["stills"]["manifest"])
                self.assertAlmostEqual(data["datasets_weights"][1] / sum(data["datasets_weights"]),
                                       data["stills"]["share"])
                self.assertEqual(data["stills"]["share"], 0.1)
                # The passed vendors are private: the template holds a placeholder the trainer refuses.
                self.assertEqual(data["stills"]["vendors"], ["your_passed_vendors"])
                self.assertTrue(cfg["folder"].endswith(self.STILLS))
                # The config passes the trainer's checks once the placeholders are filled (synthetic vendor policy).
                from tests.data.test_retrain_stills import PASSED, Fixture

                fx = Fixture()
                self.addCleanup(fx.close)
                filled = {**data, "datasets": [data["datasets"][0], "/s/stills.csv"],
                          "stills": {**data["stills"], "manifest": "/s/stills.csv"}}
                with self.assertRaisesRegex(StillsCheckError, "placeholder"):
                    check_stills_config(filled)
                filled["stills"]["vendors"] = PASSED
                self.assertEqual(check_stills_config(filled)["index"], 1)

    def test_two_gpu_stills_arm_differs_only_in_the_gpu_layout(self):
        self.two_gpu_names()
        for stage in ("pretrain", "cooldown"):
            with self.subTest(stage=stage):
                name = self.STILLS_ARM.replace("pretrain-", f"{stage}-", 1)
                base, cfg = v2(name), v2(name.replace(".yaml", f"{self.TWO_GPU}.yaml"))
                expected = {"tasks_per_node", "data.batch_size"}
                if stage == "cooldown":
                    expected.add("diagnostics.monitor.at_start")
                    self.assertFalse(cfg["diagnostics"]["monitor"]["at_start"])
                self.assertEqual(differing(base, cfg), expected)
                self.assertEqual((cfg["tasks_per_node"], cfg["data"]["batch_size"]), (2, 128))
                self.assertEqual(cfg["tasks_per_node"] * cfg["data"]["batch_size"],
                                 base["tasks_per_node"] * base["data"]["batch_size"])

    def test_checks_are_on_and_nothing_private_is_set(self):
        names = self.pretrain_names() + [n.replace("pretrain-", "cooldown-", 1) for n in self.pretrain_names()]
        names += self.two_gpu_names()
        for name in names:
            with self.subTest(config=name):
                cfg = v2(name)
                self.assertEqual(cfg["meta"]["num_log_videos"], 0)
                self.assertEqual(cfg["meta"]["wandb_project"], "your_private_wandb_project")
                self.assertEqual(cfg["meta"]["wandb_entity"], "your_wandb_entity")
                self.assertTrue(cfg["diagnostics"]["local_log"])
                self.assertTrue(cfg["diagnostics"]["run_record"])
                self.assertIsNotNone(CollapseGuard.from_config(cfg["diagnostics"]["collapse_guard"]))
                for key, value in flatten(cfg).items():
                    for v in value if isinstance(value, list) else [value]:
                        if isinstance(v, str) and v.startswith("/"):
                            self.assertTrue(v.startswith("/your_"), f"{key}: {v}")

    def test_the_trainer_refuses_them_until_wandb_is_set(self):
        with self.assertRaisesRegex(ValueError, "placeholder"):
            train.main(v2("pretrain-v2-scratch-od4-16f-8fps-lr2e-4.yaml"))


if __name__ == "__main__":
    unittest.main()
