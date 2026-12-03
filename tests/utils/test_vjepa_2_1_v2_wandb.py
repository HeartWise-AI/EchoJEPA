# tests/utils/test_vjepa_2_1_v2_wandb.py

"""The per-step feature metrics of a v2 retrain config reach W&B (fake wandb, CPU): the shipped
`configs/train_2_1/vitb16/pretrain-v2-*.yaml` with only the W&B names, the model size and the data shrunk.

Checked: `features/clip_cosine`, `features/effective_rank` and their `_last` variants at every logging step
(every `train.log_freq` iterations and the last iteration of each epoch) against `train/global_step`; their
min/max/last summaries; the collapse guard's W&B alerts on them (WARN, then ERROR at the stop); and, with the
monitor on, `monitor/rankme`, `monitor/lidar`, `monitor/drift_cosine` and `monitor/cka_prev` at every monitor
evaluation, with their summaries."""

import math
import os
import tempfile
from unittest import mock

import torch.distributed as dist

from app.vjepa_2_1 import monitor as mon
from app.vjepa_2_1 import train
from src.utils import wandb_logging
from tests.utils.test_vjepa_2_1_baseline import QuietLogs, trainer_on_cpu
from tests.utils.test_vjepa_2_1_diagnostics import v2
from tests.utils.test_vjepa_2_1_monitor import N_CLIPS, AlertingWandb, FakeMonitorClips, clip_path, write_lines
from tests.utils.test_vjepa_2_1_wandb import CROP, FRAMES, fake_init_data

FEATURE_KEYS = ("features/clip_cosine", "features/effective_rank", "features/clip_cosine_last",
                "features/effective_rank_last")
# The four monitor metrics shown next to the per-step ones (every `diagnostics.monitor.every_steps` updates).
MONITOR_KEYS = ("monitor/rankme", "monitor/lidar", "monitor/drift_cosine", "monitor/cka_prev")
ARMS = ("pretrain-v2-scratch-od4-16f-8fps-lr2e-4.yaml", "pretrain-v2-scratch-od1-16f-8fps-lr4.4e-5.yaml")


def v2_like(name, folder, ipe=12):
    """A shipped v2 config with everything that matters to logging kept: the diagnostics section, the
    collapse guard as shipped, W&B on. Shrunk to a CPU model; the placeholders a user fills are filled."""
    cfg = v2(name)
    cfg["folder"] = folder
    cfg["meta"].update(wandb_project="project", wandb_entity="entity", dtype="float32", save_every_freq=-1)
    cfg["model"].update(model_name="vit_tiny", pred_depth=4, pred_embed_dim=96, use_activation_checkpointing=False)
    cfg["data"].update(crop_size=CROP, dataset_fpcs=[FRAMES], batch_size=2, num_workers=0)
    cfg["data"].pop("exclusion_list")  # a placeholder path; the exclusion check has its own tests
    cfg["diagnostics"]["monitor"]["enabled"] = False  # placeholder files; covered in test_vjepa_2_1_monitor.py
    cfg["optimization"].update(ipe=ipe, epochs=1, warmup=0)
    return cfg


class TestV2FeatureMetricsReachWandb(QuietLogs):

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
        self.wandb = AlertingWandb()

    def run_trainer(self, cfg):
        os.makedirs(cfg["folder"], exist_ok=True)
        with trainer_on_cpu(), mock.patch.object(train, "init_data", side_effect=fake_init_data), \
                mock.patch.object(wandb_logging, "wandb", self.wandb), \
                mock.patch.object(mon, "make_monitor_dataset", side_effect=lambda **kw: FakeMonitorClips(**kw)), \
                mock.patch("torch.cuda.max_memory_allocated", return_value=0):
            train.main(cfg)
        return self.wandb.runs[-1]

    def test_the_six_headline_metrics_reach_wandb_with_summaries(self):
        """features/{effective_rank,clip_cosine} at every logging step; monitor/{rankme,lidar,drift_cosine,cka_prev}
        at every monitor evaluation (at the start, every `every_steps` updates and after the last update), with
        the monitor section as shipped except the evaluation interval and the clip-set size."""
        paths = [clip_path(i) for i in range(N_CLIPS)]
        clips, labels = os.path.join(self.tmp, "monitor_clips.csv"), os.path.join(self.tmp, "monitor_labels.csv")
        write_lines(clips, [f"{p} 0" for p in paths])
        write_lines(labels, ["path,split,ef,view"] + [
            f"{p},{'fit' if (i // 2) % 2 == 0 else 'score'},{30 + i},v{i % 3}" for i, p in enumerate(paths)])
        for name in ARMS:
            with self.subTest(config=name):
                cfg = v2_like(name, os.path.join(self.tmp, "m-" + name))
                m = cfg["diagnostics"]["monitor"]
                m.update(enabled=True, clips=clips, labels=labels, every_steps=5, batch_size=8, num_workers=0,
                         lidar_clips=8, lidar_views=2, token_rank_clips=4, knn_k=5)
                run = self.run_trainer(cfg)
                per_step = [p for p in run.logged if "features/clip_cosine" in p]
                self.assertEqual([p[wandb_logging.STEP_METRIC] for p in per_step], [0, 10, 11])
                for p in per_step:
                    for key in ("features/effective_rank", "features/clip_cosine"):
                        self.assertTrue(math.isfinite(p[key]), key)
                monitored = [p for p in run.logged if "monitor/rankme" in p]
                # Evaluated after 0 (start), 5 and 10 updates and after the last update (12).
                self.assertEqual([p[wandb_logging.STEP_METRIC] for p in monitored], [0, 5, 10, 12])
                for p in monitored:
                    for key in ("monitor/rankme", "monitor/lidar"):
                        self.assertTrue(math.isfinite(p[key]), key)
                self.assertNotIn("monitor/drift_cosine", monitored[0])  # no previous evaluation yet
                for p in monitored[1:]:
                    for key in ("monitor/drift_cosine", "monitor/cka_prev"):
                        self.assertTrue(math.isfinite(p[key]), key)
                defined = {n: kw for n, kw in run.defined}
                for key in ("features/effective_rank", "features/clip_cosine", *MONITOR_KEYS):
                    self.assertEqual(defined[key], {"step_metric": wandb_logging.STEP_METRIC,
                                                    "summary": "min,max,last"}, key)

    def test_feature_metrics_are_logged_at_every_logging_step_with_summaries(self):
        for name in ARMS:
            with self.subTest(config=name):
                cfg = v2_like(name, os.path.join(self.tmp, name))
                self.assertTrue(cfg["diagnostics"]["local_log"])
                self.assertTrue(cfg["diagnostics"]["collapse_guard"]["enabled"])
                run = self.run_trainer(cfg)
                logged = [p for p in run.logged if "features/clip_cosine" in p]
                # log_freq 10 and the epoch's last iteration (ipe 12 -> 0, 10, 11).
                self.assertEqual([p[wandb_logging.STEP_METRIC] for p in logged], [0, 10, 11])
                for p in logged:
                    for key in FEATURE_KEYS:
                        self.assertTrue(math.isfinite(p[key]), key)
                    self.assertEqual(p["diagnostics/collapse_bad_checks"], 0)  # before start_step 6000
                defined = {n: kw for n, kw in run.defined}
                for key in FEATURE_KEYS:
                    self.assertEqual(defined[key], {"step_metric": wandb_logging.STEP_METRIC,
                                                    "summary": "min,max,last"}, key)
                self.assertEqual(run.alerts, [])

    def test_the_shipped_guard_limits_send_wandb_alerts_on_the_last_level_metrics(self):
        cfg = v2_like(ARMS[0], os.path.join(self.tmp, "collapse"), ipe=8)
        guard = cfg["diagnostics"]["collapse_guard"]
        guard.update(start_step=0, patience=4, warn_after=2)  # only the timing shortened; limits as shipped
        real = train.teacher_student_diagnostics

        def collapsed(*args, **kwargs):  # the deepest level collapses; the all-level metrics stay as computed
            return {**real(*args, **kwargs), "clip_cosine_last": 0.99, "effective_rank_last": 3.0}

        with mock.patch.object(train, "teacher_student_diagnostics", side_effect=collapsed), \
                mock.patch.object(train, "log_freq", 1):
            run = self.run_trainer(cfg)
        self.assertEqual([(a[0], a[2]) for a in run.alerts],
                         [("Representation collapse warning", "WARN"), ("Run stopped: representation collapse", "ERROR")])
        self.assertIn(f"clip_cosine 0.9900 > {guard['max_clip_cosine']}", run.alerts[1][1])
        self.assertIn(f"effective_rank 3.00 < {guard['min_effective_rank']}", run.alerts[1][1])
        logged = [p for p in run.logged if "features/clip_cosine_last" in p]
        self.assertEqual([p["features/clip_cosine_last"] for p in logged], [0.99] * 4)
        self.assertEqual([p["diagnostics/collapse_bad_checks"] for p in logged], [1, 2, 3, 4])
        self.assertTrue([p for p in run.logged if p.get("diagnostics/collapse_stop") == 1])
        self.assertTrue(run.finished)
