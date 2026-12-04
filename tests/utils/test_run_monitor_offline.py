# tests/utils/test_run_monitor_offline.py

"""app/vjepa_2_1/run_monitor_offline.py on CPU: tiny checkpoints of the trainer's layout, synthetic monitor clips.
One row per checkpoint in step order, drift between consecutive checkpoints, restart, strict loading, explicit
preprocessing, and W&B (off by default)."""

import csv
import math
import os
import pickle
import tempfile
import types
import unittest
import warnings
from unittest import mock

import torch
import yaml

from app.vjepa_2_1 import monitor as mon
from app.vjepa_2_1 import run_monitor_offline as off
from app.vjepa_2_1.check_checkpoint import build_models
from src.utils import wandb_logging
from tests.utils.test_vjepa_2_1_baseline import QuietLogs, tiny_config
from tests.utils.test_vjepa_2_1_monitor import (
    CROP,
    FRAMES,
    N_CLIPS,
    AlertingWandb,
    FakeMonitorClips,
    clip_path,
    write_lines,
)


def save_checkpoint(path, cfg, epoch, seed):
    """A checkpoint as the trainer saves it (DDP `module.` prefix), weights perturbed per `seed`."""
    encoder, predictor, target = build_models(cfg)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for model in (encoder, target):
            for p in model.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    prefixed = lambda m: {f"module.{k}": v for k, v in m.state_dict().items()}  # noqa: E731
    torch.save({"encoder": prefixed(encoder), "predictor": prefixed(predictor), "target_encoder": prefixed(target),
                "opt": {}, "scaler": None, "epoch": epoch, "loss": 0.0, "batch_size": 2, "world_size": 1,
                "lr": 1e-4}, path)
    return path


class TestRunMonitorOffline(QuietLogs):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.cfg = tiny_config(self.tmp)
        self.cfg["meta"]["dtype"] = "float32"
        self.config = os.path.join(self.tmp, "params.yaml")
        with open(self.config, "w") as f:
            yaml.safe_dump(self.cfg, f)
        self.clips = os.path.join(self.tmp, "monitor_clips.csv")
        paths = [clip_path(i) for i in range(N_CLIPS)]
        write_lines(self.clips, [f"{p} 0" for p in paths])
        self.labels = os.path.join(self.tmp, "monitor_labels.csv")
        write_lines(self.labels, ["path,split,ef,view"] + [
            f"{p},{'fit' if (i // 2) % 2 == 0 else 'score'},{30 + i},v{i % 3}" for i, p in enumerate(paths)])
        self.ckpts = {e: save_checkpoint(os.path.join(self.tmp, f"e{e}.pth.tar"), self.cfg, e, e) for e in (2, 4, 6)}
        self.out = os.path.join(self.tmp, "out")

    def argv(self, *checkpoints, **extra):
        a = ["--config", self.config, "--ipe", "10", "--fps", "8", "--frames", str(FRAMES),
             "--temporal-padding", "black", "--square", "none", "--clips", self.clips, "--labels", self.labels,
             "--batch-size", "8", "--num-workers", "0", "--lidar-clips", "8", "--lidar-views", "2",
             "--token-rank-clips", "4", "--knn-k", "5", "--out", self.out]
        for c in checkpoints:
            a += ["--checkpoint", c]
        for k, v in extra.items():
            a += [f"--{k.replace('_', '-')}", v]
        return a

    def run_offline(self, argv, wandb=None):
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch.object(mon, "make_monitor_dataset", side_effect=lambda **kw: FakeMonitorClips(**kw)), \
                mock.patch.object(wandb_logging, "wandb", wandb):
            return off.main(argv)

    def rows(self):
        with open(os.path.join(self.out, off.RESULTS_FILE)) as f:
            return list(csv.DictReader(f))

    def test_one_row_per_checkpoint_in_step_order_with_drift(self):
        # Given out of order; the cooldown-like checkpoint has an explicit step.
        rc = self.run_offline(self.argv(self.ckpts[4], f"{self.ckpts[6]}@75", self.ckpts[2]))
        self.assertEqual(rc, 0)
        rows = self.rows()
        self.assertEqual([int(r["step"]) for r in rows], [20, 40, 75])
        self.assertEqual([r["epoch"] for r in rows], ["2", "4", "6"])
        self.assertEqual(list(rows[0])[:4], list(off.ID_COLUMNS))
        self.assertEqual(list(rows[0])[4:], list(mon.MONITOR_COLUMNS))
        self.assertEqual(rows[0]["drift_cosine"], "nan")  # nothing before the first checkpoint
        for r in rows:
            self.assertEqual(float(r["clips"]), N_CLIPS - 1)  # clip 5 of the fake set fails to load
            for key in ("rankme", "lidar", "token_effective_rank", "probe/ef_ridge_mae", "probe/view_knn_acc"):
                self.assertTrue(math.isfinite(float(r[key])), key)
        for r in rows[1:]:
            self.assertGreater(float(r["drift_cosine"]), 0)
            self.assertTrue(math.isfinite(float(r["cka_prev"])))
        self.assertEqual(rows[0]["plateau"], "nan")  # no plateau tracking offline
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, off.BANKS_DIR))),
                         ["step_20.pt", "step_40.pt", "step_75.pt"])
        self.assertFalse(os.path.exists(os.path.join(self.out, mon.MONITOR_FILE)))  # the runner keeps its own CSV

    def test_a_restart_skips_done_steps_and_measures_drift_from_the_saved_bank(self):
        self.run_offline(self.argv(self.ckpts[2], self.ckpts[4]))
        first = self.rows()
        with mock.patch.object(off.OfflineMonitor, "evaluate", autospec=True,
                               side_effect=off.OfflineMonitor.evaluate) as evaluate:
            self.run_offline(self.argv(self.ckpts[2], self.ckpts[4], self.ckpts[6]))
        self.assertEqual([c.args[3] for c in evaluate.call_args_list], [60])  # only the new step
        rows = self.rows()
        self.assertEqual(rows[:2], first)
        self.assertEqual([int(r["step"]) for r in rows], [20, 40, 60])
        self.assertTrue(math.isfinite(float(rows[2]["drift_cosine"])))  # against step 40's saved bank
        with open(os.path.join(self.out, off.RUN_FILE)) as f:
            self.assertEqual(len(f.read().splitlines()), 2)  # one record per start

    def test_another_clip_set_starts_over(self):
        self.run_offline(self.argv(self.ckpts[2]))
        write_lines(self.clips, [f"{clip_path(i)} 0" for i in range(N_CLIPS - 2)])
        argv = self.argv(self.ckpts[2])
        i = argv.index("--labels")
        self.run_offline(argv[:i] + argv[i + 2:])  # the labels name clips no longer in the set
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["clips_sha256"], rows[1]["clips_sha256"])

    def test_a_checkpoint_of_another_model_is_refused(self):
        other = tiny_config(self.tmp)
        other["model"].update(model_name="vit_small", pred_embed_dim=96)
        path = save_checkpoint(os.path.join(self.tmp, "small.pth.tar"), other, 1, 1)
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            self.run_offline(self.argv(path))

    def test_checkpoints_banks_and_monitor_state_are_read_with_load_weights(self):
        # `load_weights` refuses a TorchScript archive on every torch version; torch < 2.6 runs one even with
        # `torch.load(weights_only=True)`.
        archive = os.path.join(self.tmp, "archive.pt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.jit.save(torch.jit.script(torch.nn.Identity()), archive)
        bank = os.path.join(self.tmp, "bank")
        os.makedirs(os.path.join(bank, off.BANKS_DIR))
        off.save_bank(bank, 5, "ckpt", "sha", torch.zeros(2, 3))
        state = types.SimpleNamespace(state_path=archive, clips_sha256="sha", previous=None)
        with mock.patch.object(off, "load_weights", wraps=off.load_weights) as read, \
                mock.patch.object(mon, "load_weights", wraps=mon.load_weights) as read_state, \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(off.read_checkpoint(self.ckpts[2])["epoch"], 2)
            self.assertEqual(off.load_bank(bank, 5, "sha").shape, (2, 3))
            with self.assertRaises((pickle.UnpicklingError, RuntimeError)):
                off.read_checkpoint(archive)
            mon.FeatureMonitor._load_state(state, 0)       # refused: a warning and a new history
        self.assertEqual(read.call_args_list, [mock.call(self.ckpts[2], map_location="cpu"),
                                               mock.call(off.bank_path(bank, 5), map_location="cpu"),
                                               mock.call(archive, map_location="cpu")])
        read_state.assert_called_once_with(archive, map_location="cpu")
        self.assertIsNone(state.previous)

    def test_the_preprocessing_is_required_and_a_step_needs_ipe_or_at(self):
        argv = self.argv(self.ckpts[2])
        i = argv.index("--temporal-padding")
        with self.assertRaises(SystemExit):
            off.parse_args(argv[:i] + argv[i + 2:])
        with self.assertRaisesRegex(ValueError, "@STEP"):
            off.plan([self.ckpts[2]], None)
        self.assertEqual(off.plan([f"{self.ckpts[2]}@7"], None)[0][0], 7)
        with self.assertRaisesRegex(ValueError, "same step"):
            off.plan([f"{self.ckpts[2]}@7", f"{self.ckpts[4]}@7"], None)
        self.assertEqual(off.parse_checkpoint("/a/b@c/e2.pth.tar"), ("/a/b@c/e2.pth.tar", None))

    def test_preprocessing_is_passed_to_the_clips(self):
        seen = {}

        def capture(**kw):
            seen.update(kw)
            return FakeMonitorClips(**kw)

        argv = self.argv(self.ckpts[2])
        argv[argv.index("--temporal-padding") + 1] = "cycle"
        argv[argv.index("--square") + 1] = "resize"
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch.object(mon, "make_monitor_dataset", side_effect=capture):
            off.main(argv)
        self.assertEqual((seen["fps"], seen["frames"], seen["temporal_padding"], seen["square"], seen["crop_size"]),
                         (8, FRAMES, "cycle", "resize", CROP))
        self.assertFalse(seen["fractional_frame_step"])
        # A run trained with exact-rate clips (encoder v3) is monitored with them.
        seen.clear()
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch.object(mon, "make_monitor_dataset", side_effect=capture):
            off.main(self.argv(self.ckpts[4]) + ["--fractional-frame-step"])
        self.assertTrue(seen["fractional_frame_step"])

    def test_wandb_is_off_by_default_and_logs_every_row_when_asked(self):
        fake = AlertingWandb()
        self.run_offline(self.argv(self.ckpts[2], self.ckpts[4]), wandb=fake)
        self.assertEqual(fake.calls, [])
        self.run_offline(self.argv(self.ckpts[2], self.ckpts[4], wandb_project="p", wandb_entity="e",
                                   wandb_run_name="calibration"), wandb=fake)
        run = fake.runs[-1]
        logged = [p for p in run.logged if "monitor/rankme" in p]
        self.assertEqual([p[wandb_logging.STEP_METRIC] for p in logged], [20, 40])
        self.assertIn("monitor/cka_prev", logged[1])
        self.assertTrue(run.finished)
        self.assertEqual(fake.calls[-1]["settings"], wandb_logging.PRIVATE_WANDB_SETTINGS)
        self.assertNotIn(os.sep, str(fake.calls[-1]["config"]["offline_monitor"]["clips"]))


if __name__ == "__main__":
    unittest.main()
