# tests/utils/test_vjepa_2_1_monitor.py

"""The V-JEPA 2.1 feature monitor (`diagnostics.monitor`, app/vjepa_2_1/monitor.py) on CPU: the bank
metrics on spectra of known rank and decay, the cheap probe, the labels file checks, the plateau
notice, W&B alerts, the gather of rank shards, and the trainer with the monitor on (logs, files, and
an unchanged training trajectory)."""

import csv
import glob
import math
import os
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_2_1 import monitor as mon
from app.vjepa_2_1 import train
from app.vjepa_2_1.utils import CollapseGuard
from src.utils import wandb_logging
from tests.utils.test_vjepa_2_1_baseline import CONFIG_DIR, QuietLogs, trainer_on_cpu
from tests.utils.test_vjepa_2_1_wandb import FakeRun, FakeWandb, config, fake_init_data


def centred_orthonormal(n, k, seed=0):
    """[n, k] orthonormal columns orthogonal to the all-ones vector (so the rows have zero mean)."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, k, generator=g, dtype=torch.float64)
    a = a - a.mean(dim=0, keepdim=True)
    q, _ = torch.linalg.qr(a)
    return q


def with_spectrum(singular_values, n, d, seed=0):
    """[n, d] centred features whose singular values are `singular_values`."""
    k = len(singular_values)
    q = centred_orthonormal(n, k, seed)
    v, _ = torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(seed + 2), dtype=torch.float64))
    return q @ torch.diag(torch.as_tensor(singular_values, dtype=torch.float64)) @ v.T


class TestBankMetrics(unittest.TestCase):

    def test_rankme_counts_equal_directions(self):
        for r in (1, 5, 17):
            with self.subTest(rank=r):
                x = with_spectrum([3.0] * r, n=200, d=64) + 5.0  # a shared offset does not count
                self.assertAlmostEqual(mon.rankme(x), r, delta=1e-2)  # eps
                m = mon.spectrum_metrics(x)
                self.assertAlmostEqual(m["rankme"], r, delta=1e-2)
                self.assertAlmostEqual(m["participation_ratio"], r, delta=1e-6)
                self.assertAlmostEqual(m["top_eig_share"], 1 / r, delta=1e-6)
                self.assertAlmostEqual(m["rankme_frac"], r / 64, delta=1e-4)

    def test_rankme_is_not_capped_by_a_batch(self):
        x = with_spectrum([1.0] * 100, n=1000, d=128)
        self.assertAlmostEqual(mon.rankme(x), 100, delta=1e-2)
        self.assertLess(mon.rankme(x[:64]), 64)  # 64 rows can show at most 63 directions

    def test_collapsed_features(self):
        x = torch.ones(50, 16) * torch.arange(16.0)
        m = mon.spectrum_metrics(x)
        self.assertEqual(m["rankme"], 0.0)
        self.assertAlmostEqual(m["mean_cosine"], 1.0, places=6)
        self.assertAlmostEqual(m["uniformity"], 0.0, places=6)
        self.assertAlmostEqual(m["feature_std"], 0.0, places=6)

    def test_alpha_req_recovers_a_power_law(self):
        for alpha in (0.5, 1.0, 2.0):
            with self.subTest(alpha=alpha):
                k = torch.arange(1, 129, dtype=torch.float64)
                n = 400
                x = with_spectrum(((n - 1) * k ** -alpha).sqrt(), n=n, d=128)
                eig = mon.covariance_eigenvalues(x)
                self.assertTrue(torch.allclose(eig[:128], k ** -alpha, rtol=1e-6))
                self.assertAlmostEqual(mon.alpha_req(eig), alpha, places=6)
        self.assertTrue(math.isnan(mon.alpha_req(torch.ones(8))))  # too few eigenvalues to fit

    def test_cosine_and_uniformity_on_known_points(self):
        self.assertAlmostEqual(mon.mean_cosine(torch.eye(6)), 0.0, places=9)
        self.assertAlmostEqual(mon.uniformity(torch.tensor([[1.0, 0.0], [-1.0, 0.0]])), -8.0, places=6)
        self.assertAlmostEqual(mon.feature_std(torch.cat([torch.eye(32), -torch.eye(32)])), 1.0, delta=0.02)

    def test_lidar_counts_separable_directions(self):
        r, d = 6, 32
        means = torch.cat([10 * torch.eye(d)[:r], -10 * torch.eye(d)[:r]])  # 2r clips spread on r axes
        # Views at +-0.01 along every axis: the within-clip covariance is exactly isotropic.
        offsets = 0.01 * torch.cat([torch.eye(d), -torch.eye(d)])
        views = means[:, None, :] + offsets[None]
        self.assertAlmostEqual(mon.lidar(views), r, delta=0.01)
        self.assertAlmostEqual(mon.lidar(views[:r]), r - 1, delta=0.01)  # r clips: at most r - 1
        self.assertTrue(math.isnan(mon.lidar(views[:, :1])))  # one view per clip has no within-clip spread

    def test_token_effective_rank_leaves_padding_out(self):
        tokens = torch.zeros(1, 6, 4)
        tokens[0, :4] = torch.eye(4) * 2
        tokens[0, 4:] = 100.0
        valid = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.float32).view(1, 6, 1)
        rank_valid = mon.token_effective_ranks(tokens, valid)[0]
        self.assertAlmostEqual(rank_valid, mon.rankme(tokens[0, :4]), places=4)
        self.assertNotAlmostEqual(mon.token_effective_ranks(tokens)[0], rank_valid, places=2)

    def test_drift_and_cka(self):
        x = with_spectrum([3.0, 2.0, 1.0], n=50, d=8)
        rotation, _ = torch.linalg.qr(torch.randn(8, 8, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
        self.assertAlmostEqual(mon.linear_cka(x, 4 * x @ rotation), 1.0, places=9)
        self.assertAlmostEqual(mon.paired_cosine_drift(x, x), 0.0, places=9)
        self.assertLess(mon.linear_cka(x, torch.randn(50, 8, generator=torch.Generator().manual_seed(2))), 0.6)


def write_lines(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def clip_path(i):
    """An archive-like path: <root>/<year>/<patient>/<study>/<file>, 2 clips per patient."""
    return f"/data/2020/p{i // 2}/s{i // 2}/clip{i}.mp4"


class LabelledBank:
    """A synthetic bank: 4 view clusters; EF a linear function of the features plus small noise."""

    def __init__(self, tmp, n=200, d=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.paths = [clip_path(i) for i in range(n)]
        self.manifest = os.path.join(tmp, "clips.csv")
        write_lines(self.manifest, [f"{p} 0" for p in self.paths])
        centres = 4 * torch.randn(4, d, generator=g)
        view = (torch.arange(n) // 4) % 4  # every view in both splits
        self.bank = centres[view] + torch.randn(n, d, generator=g)
        w = torch.randn(d, generator=g)
        ef = 55 + 3 * (self.bank @ w) / w.norm() + 0.5 * torch.randn(n, generator=g)
        self.labels = os.path.join(tmp, "labels.csv")
        rows = ["path,split,ef,view"]
        for i in range(n):
            split = "fit" if (i // 2) % 2 == 0 else "score"  # by patient
            rows.append(f"{self.paths[i]},{split},{float(ef[i].clamp(1, 99)):.3f},v{int(view[i])}")
        write_lines(self.labels, rows)


class TestProbe(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def test_probe_beats_the_constant_and_majority_baselines(self):
        data = LabelledBank(self.tmp)
        labels = mon.MonitorLabels(data.labels, data.paths)
        self.assertEqual(labels.counts(), {"ef": {"fit": 100, "score": 100}, "view": {"fit": 100, "score": 100}})
        out = mon.probe_metrics(data.bank, labels)
        self.assertLess(out["probe/ef_ridge_mae"], 0.3 * out["probe/ef_const_mae"])
        self.assertGreater(out["probe/ef_ridge_r"], 0.95)
        self.assertLess(out["probe/ef_knn_mae"], out["probe/ef_const_mae"])
        self.assertGreater(out["probe/view_knn_acc"], 0.95)
        self.assertGreater(out["probe/view_ridge_bacc"], 0.95)
        self.assertLess(out["probe/view_majority_acc"], 0.5)

    def test_failed_clips_are_left_out(self):
        data = LabelledBank(self.tmp)
        labels = mon.MonitorLabels(data.labels, data.paths)
        bank = data.bank.clone()
        bank[:20] = float("nan")
        out = mon.probe_metrics(bank, labels)
        self.assertTrue(all(math.isfinite(v) for v in out.values()))

    def test_random_features_score_near_chance(self):
        data = LabelledBank(self.tmp)
        labels = mon.MonitorLabels(data.labels, data.paths)
        noise = torch.randn(200, 16, generator=torch.Generator().manual_seed(5))
        out = mon.probe_metrics(noise, labels)
        self.assertLess(out["probe/view_knn_acc"], 0.5)
        self.assertGreater(out["probe/ef_ridge_mae"], 0.7 * out["probe/ef_const_mae"])


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestMetricsOnGPU(unittest.TestCase):
    """The monitor measures on the training device. Every metric must run there and give the CPU value
    (alpha_req once built its index vector on the CPU: 'Expected all tensors to be on the same device')."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def assertSameMetrics(self, cpu, gpu):
        self.assertEqual(set(cpu), set(gpu))
        for key in cpu:
            if math.isnan(cpu[key]):
                self.assertTrue(math.isnan(gpu[key]), key)
            else:
                self.assertAlmostEqual(cpu[key], gpu[key], places=4, msg=key)

    def test_spectrum_lidar_and_probes_run_on_cuda(self):
        g = torch.Generator().manual_seed(3)
        bank = torch.randn(300, 64, generator=g) @ torch.randn(64, 64, generator=g)
        self.assertTrue(math.isfinite(mon.spectrum_metrics(bank)["alpha_req"]))
        self.assertSameMetrics(mon.spectrum_metrics(bank), mon.spectrum_metrics(bank.cuda()))
        views = torch.randn(50, 4, 32, generator=g)
        self.assertAlmostEqual(mon.lidar(views), mon.lidar(views.cuda()), places=4)
        data = LabelledBank(self.tmp)
        labels = mon.MonitorLabels(data.labels, data.paths)
        self.assertSameMetrics(mon.probe_metrics(data.bank, labels), mon.probe_metrics(data.bank.cuda(), labels))


class TestLabelsFile(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.paths = [clip_path(i) for i in range(60)]

    def labels(self, rows, header="path,split,ef,view"):
        path = os.path.join(self.tmp, "labels.csv")
        write_lines(path, [header] + rows)
        return path

    def good_rows(self):
        return [f"{p},{'fit' if (i // 2) % 2 == 0 else 'score'},{40 + i % 20},v{i % 3}" for i, p in enumerate(self.paths)]

    def refused(self, rows, pattern, header="path,split,ef,view"):
        with self.assertRaisesRegex(ValueError, pattern) as caught:
            mon.MonitorLabels(self.labels(rows, header), self.paths)
        self.assertNotIn("/data/", str(caught.exception))  # counts only, never paths
        return caught.exception

    def test_a_good_file(self):
        labels = mon.MonitorLabels(self.labels(self.good_rows()), self.paths)
        self.assertEqual(labels.view_classes, ["v0", "v1", "v2"])
        self.assertEqual(labels.counts()["ef"], {"fit": 30, "score": 30})

    def test_ef_only_and_empty_values(self):
        rows = [f"{p},{'fit' if (i // 2) % 2 == 0 else 'score'},{'' if i < 4 else 50}" for i, p in enumerate(self.paths)]
        labels = mon.MonitorLabels(self.labels(rows, "path,split,ef"), self.paths)
        self.assertEqual(labels.counts(), {"ef": {"fit": 28, "score": 28}})

    def test_refusals(self):
        rows = self.good_rows()
        self.refused(rows[:-1] + ["/data/2020/px/sx/other.mp4,fit,50,v0"], "1 paths are not in the monitor clips")
        self.refused(rows + rows[:1], "listed more than once")
        self.refused([r.replace(",score,", ",test,") for r in rows], "split other than")
        self.refused([r.replace(",fit,", ",score,", 1) if i == 0 else r for i, r in enumerate(rows)],
                     "1 patients are in both")
        self.refused([r.rsplit(",", 2)[0] + ",150," + r.rsplit(",", 1)[1] if i == 3 else r
                      for i, r in enumerate(rows)], r"1 `ef` values")
        self.refused(rows[:18], "only")  # 10 fit, 8 score
        self.refused([r.rsplit(",", 2)[0] for r in rows], "needs an `ef` and/or a `view`", header="path,split")
        self.refused(rows, "missing columns", header="video,split,ef,view")


class TestConfig(unittest.TestCase):

    def test_absent_or_disabled(self):
        self.assertIsNone(mon.MonitorConfig.from_config(None))
        self.assertIsNone(mon.MonitorConfig.from_config({"enabled": False, "clips": "/your_monitor/x.csv"}))

    def test_placeholders_and_bad_keys_are_refused(self):
        with self.assertRaisesRegex(ValueError, "placeholder"):
            mon.MonitorConfig.from_config({"enabled": True, "clips": "/your_monitor/clips.csv"})
        with self.assertRaisesRegex(ValueError, "placeholder"):
            mon.MonitorConfig.from_config({"enabled": True, "clips": "/a.csv", "labels": "/your_monitor/l.csv"})
        with self.assertRaisesRegex(ValueError, "Unknown diagnostics.monitor keys"):
            mon.MonitorConfig.from_config({"enabled": True, "clips": "/a.csv", "every": 5})
        with self.assertRaisesRegex(ValueError, "required"):
            mon.MonitorConfig.from_config({"enabled": True})
        with self.assertRaisesRegex(ValueError, "not trackable"):
            mon.MonitorConfig.from_config({"enabled": True, "clips": "/a.csv", "plateau": {"metrics": ["loss"]}})
        with self.assertRaisesRegex(ValueError, "lidar_views"):
            mon.MonitorConfig.from_config({"enabled": True, "clips": "/a.csv", "lidar_views": 1})

    def test_defaults(self):
        cfg = mon.MonitorConfig.from_config({"enabled": True, "clips": "/a.csv"})
        self.assertEqual((cfg.every_steps, cfg.lidar_clips, cfg.lidar_views, cfg.knn_k), (1000, 1024, 8, 20))
        self.assertEqual(cfg.plateau.metrics, ["rankme", "probe/ef_ridge_mae"])
        self.assertIsNone(mon.MonitorConfig.from_config(
            {"enabled": True, "clips": "/a.csv", "plateau": {"enabled": False}}).plateau)


class TestPlateau(unittest.TestCase):

    def test_improving_metrics_never_plateau(self):
        tracker = mon.PlateauTracker(["rankme"], window=3, min_rel_improvement=0.01)
        for step, value in enumerate([10, 12, 14, 16, 18, 20, 22]):
            self.assertEqual(tracker.update(step, {"rankme": value}), (False, False))

    def test_a_flat_metric_plateaus_once(self):
        tracker = mon.PlateauTracker(["rankme", "probe/ef_ridge_mae"], window=3, min_rel_improvement=0.01)
        results = [tracker.update(s, {"rankme": v, "probe/ef_ridge_mae": m})
                   for s, (v, m) in enumerate([(10, 8.0), (20, 6.0), (20.1, 5.99), (20.0, 6.0), (20.1, 6.0),
                                               (20.0, 6.0)])]
        self.assertEqual([r[0] for r in results], [False, False, False, False, True, True])
        self.assertEqual([r[1] for r in results], [False, False, False, False, True, False])

    def test_one_improving_metric_is_enough(self):
        tracker = mon.PlateauTracker(["rankme", "probe/ef_ridge_mae"], window=2)
        for s, (v, m) in enumerate([(10, 8.0), (10, 7.0), (10, 6.0), (10, 5.0)]):
            plateau, _ = tracker.update(s, {"rankme": v, "probe/ef_ridge_mae": m})
        self.assertFalse(plateau)

    def test_missing_values_are_ignored(self):
        tracker = mon.PlateauTracker(["rankme", "probe/ef_ridge_mae"], window=1)
        tracker.update(0, {"rankme": 10.0})
        self.assertEqual(tracker.update(1, {"rankme": 10.0}), (True, True))

    def test_state_survives_a_restart_and_drops_rerun_steps(self):
        tracker = mon.PlateauTracker(["rankme"], window=2)
        for s in (1000, 2000, 3000, 4000):
            tracker.update(s, {"rankme": 10.0})
        restored = mon.PlateauTracker(["rankme"], window=2)
        restored.load_state_dict(tracker.state_dict(), before_step=3000)
        self.assertEqual([s for s, _ in restored.history], [1000, 2000, 3000])
        self.assertTrue(restored.plateau)
        restored.update(2000, {"rankme": 50.0})  # an evaluation re-run replaces it and later ones
        self.assertEqual([s for s, _ in restored.history], [1000, 2000])


class AlertingRun(FakeRun):
    def alert(self, title, text, level=None):
        self.alerts.append((title, text, level))


class AlertingWandb(FakeWandb):
    def init(self, **kwargs):
        run = super().init(**kwargs)
        alerting = AlertingRun(**vars(run), alerts=[], defined=[])
        alerting.define_metric = lambda name, **kw: alerting.defined.append((name, kw))
        self.runs[-1] = alerting
        return alerting


class TestAlerts(unittest.TestCase):

    def test_no_wandb_is_a_no_op(self):
        self.assertFalse(mon.send_alert(None, "t", "x"))

    def test_a_failing_alert_only_warns(self):
        with self.assertLogs(level="WARNING"):
            self.assertFalse(mon.send_alert(FakeRun(), "title", "text"))  # FakeRun has no alert

    def test_an_alert_is_sent(self):
        run = AlertingRun(alerts=[])
        self.assertTrue(mon.send_alert(run, "x" * 80, "text", level="ERROR"))
        self.assertEqual(run.alerts, [("x" * 63, "text", "ERROR")])

    def test_the_guard_warns_once_per_bad_streak(self):
        guard = CollapseGuard(start_step=0, max_clip_cosine=0.9, patience=5, warn_after=2)
        seen = []
        for step, cosine in enumerate([0.95, 0.95, 0.95, 0.5, 0.95, 0.95]):
            guard.update(step, cosine, 40.0)
            seen.append(guard.pop_warning())
        self.assertEqual([w is not None for w in seen], [False, True, False, False, False, True])
        self.assertIn("2 consecutive bad checks from step 0 to step 1 (the run stops at 5)", seen[1])
        self.assertEqual(CollapseGuard(start_step=0, max_clip_cosine=0.9, patience=50).warn_after, 10)
        with self.assertRaisesRegex(ValueError, "warn_after"):
            CollapseGuard(start_step=0, max_clip_cosine=0.9, patience=5, warn_after=6)


def _gather_worker(rank, world, store, n, out):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    try:
        idx = mon.shard_indices(n, rank, world)
        feats = torch.tensor([[float(i), float(i) ** 2] for i in idx]).view(-1, 2)
        shard = {"indices": idx, "features": feats, "failed": 0,
                 "lidar": {i: torch.full((2, 2), float(i)) for i in idx if i < 4}, "token_ranks": {i: i / 10 for i in idx}}
        shards = mon.gather_objects(shard)
        if rank == 0:
            bank, views, token_ranks = mon.merge_shards(shards, n)
            torch.save({"bank": bank, "views": views, "token_ranks": token_ranks}, out)
    finally:
        dist.destroy_process_group()


class TestGather(unittest.TestCase):

    def test_fake_ranks_rebuild_the_manifest_order(self):
        n, world = 11, 3
        shards = []
        for rank in range(world):
            idx = mon.shard_indices(n, rank, world)
            shards.append({"indices": idx, "features": torch.tensor(idx, dtype=torch.float32)[:, None].repeat(1, 4),
                           "lidar": {i: torch.full((3, 4), float(i)) for i in idx if i < 5},
                           "token_ranks": {i: float(i) for i in idx}})
        self.assertEqual(sorted(i for s in shards for i in s["indices"]), list(range(n)))
        bank, views, token_ranks = mon.merge_shards(shards, n)
        self.assertTrue(torch.equal(bank[:, 0], torch.arange(n, dtype=torch.float32)))
        self.assertTrue(torch.equal(views[:, 0, 0], torch.arange(5, dtype=torch.float32)))
        self.assertEqual(token_ranks, [float(i) for i in range(n)])

    def test_a_missing_shard_leaves_nan_rows_and_overlaps_are_refused(self):
        shard = {"indices": [0, 2], "features": torch.ones(2, 3)}
        bank, views, _ = mon.merge_shards([shard, {"indices": [], "features": torch.zeros(0, 3)}], 4)
        self.assertEqual(torch.isfinite(bank).all(dim=1).tolist(), [True, False, True, False])
        self.assertIsNone(views)
        with self.assertRaisesRegex(ValueError, "same clip"):
            mon.merge_shards([shard, shard], 4)

    def test_two_real_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.pt")
            mp.spawn(_gather_worker, args=(2, os.path.join(tmp, "store"), 7, out), nprocs=2, join=True)
            got = torch.load(out, weights_only=False)
        self.assertTrue(torch.equal(got["bank"][:, 0], torch.arange(7, dtype=torch.float32)))
        self.assertTrue(torch.equal(got["bank"][:, 1], torch.arange(7, dtype=torch.float32) ** 2))
        self.assertEqual(got["views"].shape, (4, 2, 2))
        self.assertEqual(got["token_ranks"], [i / 10 for i in range(7)])


# -- the trainer with the monitor on ----------------------------------------------------------------

FRAMES, CROP, N_CLIPS = 4, 64, 48


class FakeMonitorClips(torch.utils.data.Dataset):
    """Monitor clips without video files: fixed content per manifest index (its own generator, never
    the global one); clip 5 fails to load."""

    def __init__(self, indices, **_):
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        g = torch.Generator().manual_seed(index)
        ok = index != 5
        clip = torch.randn(3, FRAMES, CROP, CROP, generator=g) if ok else torch.zeros(3, FRAMES, CROP, CROP)
        indices = torch.arange(FRAMES) if ok else torch.full((FRAMES,), -1)
        return clip, indices, index, ok


class TestTrainerMonitor(QuietLogs):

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
        self.paths = [clip_path(i) for i in range(N_CLIPS)]
        self.clips = os.path.join(self.tmp, "monitor_clips.csv")
        write_lines(self.clips, [f"{p} 0" for p in self.paths])
        self.labels = os.path.join(self.tmp, "monitor_labels.csv")
        write_lines(self.labels, ["path,split,ef,view"] + [
            f"{p},{'fit' if (i // 2) % 2 == 0 else 'score'},{30 + i},v{i % 3}" for i, p in enumerate(self.paths)])

    def run_trainer(self, cfg):
        os.makedirs(cfg["folder"], exist_ok=True)
        with trainer_on_cpu(), mock.patch.object(train, "init_data", side_effect=fake_init_data), \
                mock.patch.object(wandb_logging, "wandb", self.wandb), \
                mock.patch.object(mon, "make_monitor_dataset", side_effect=lambda **kw: FakeMonitorClips(**kw)), \
                mock.patch("torch.cuda.max_memory_allocated", return_value=0):
            train.main(cfg)
        return self.wandb.runs[-1] if self.wandb.runs else None

    def cfg(self, name="pretrain", wandb=True, epochs=2, monitor=True, **extra):
        cfg = config(os.path.join(self.tmp, name), epochs=epochs, wandb=wandb)
        cfg["diagnostics"] = {"local_log": True}
        if monitor:
            cfg["diagnostics"]["monitor"] = {
                "enabled": True, "clips": self.clips, "labels": self.labels, "every_steps": 2, "batch_size": 8,
                "num_workers": 0, "lidar_clips": 8, "lidar_views": 2, "token_rank_clips": 4, "knn_k": 5,
                "plateau": {"window": 1, "min_rel_improvement": 10.0}, **extra}
        return cfg

    def read_monitor(self, cfg):
        with open(os.path.join(cfg["folder"], mon.MONITOR_FILE)) as f:
            return list(csv.DictReader(f))

    def test_monitor_logs_files_and_wandb(self):
        cfg = self.cfg()
        run = self.run_trainer(cfg)
        rows = self.read_monitor(cfg)
        self.assertEqual([int(r["step"]) for r in rows], [0, 2, 4])  # start, then every 2 updates
        for r in rows:
            self.assertEqual(float(r["clips"]), N_CLIPS - 1)
            self.assertEqual(float(r["clips_failed"]), 1)
            for key in ("rankme", "alpha_req", "mean_cosine", "uniformity", "lidar", "token_effective_rank",
                        "probe/ef_ridge_mae", "probe/view_knn_acc", "seconds"):
                self.assertTrue(math.isfinite(float(r[key])), key)
            self.assertLessEqual(float(r["rankme"]), N_CLIPS - 2)
        self.assertEqual(rows[0]["drift_cosine"], "nan")
        self.assertTrue(math.isfinite(float(rows[1]["cka_prev"])))
        logged = [p for p in run.logged if "monitor/rankme" in p]
        self.assertEqual([p[wandb_logging.STEP_METRIC] for p in logged], [0, 2, 4])
        self.assertFalse([k for p in logged for k in p if isinstance(k, str) and "/data/" in k])
        # The plateau setting (window 1, impossible 1000% gain) flags a plateau at the second evaluation.
        self.assertEqual([float(r["plateau"]) for r in rows], [0.0, 1.0, 1.0])
        self.assertEqual([a[0] for a in run.alerts], ["Pretraining monitor plateau"])
        defined = {name: kw for name, kw in run.defined}
        self.assertEqual(defined["monitor/rankme"]["summary"], "min,max,last")
        self.assertEqual(defined["features/effective_rank_last"]["step_metric"], wandb_logging.STEP_METRIC)
        self.assertTrue(os.path.exists(os.path.join(cfg["folder"], mon.MONITOR_STATE_FILE)))

    def test_the_monitor_does_not_change_training(self):
        losses = []
        for name, monitor in (("without", False), ("with", True)):
            cfg = self.cfg(name=name, wandb=False, monitor=monitor)
            self.run_trainer(cfg)
            with open(os.path.join(cfg["folder"], train.DIAGNOSTICS_FILE)) as f:
                losses.append([(r["loss"], r["grad_norm"], r["effective_rank"]) for r in csv.DictReader(f)])
        self.assertEqual(losses[0], losses[1])

    def test_a_restart_keeps_the_history(self):
        cfg = self.cfg(epochs=1)
        self.run_trainer(cfg)
        cfg = self.cfg(epochs=2)
        self.run_trainer(cfg)
        rows = self.read_monitor(cfg)
        self.assertEqual([int(r["step"]) for r in rows], [0, 2, 4])  # no second start evaluation
        self.assertTrue(math.isfinite(float(rows[2]["drift_cosine"])))  # compared with step 2 from job 1

    def test_without_labels_no_probe(self):
        cfg = self.cfg(labels=None)
        self.run_trainer(cfg)
        rows = self.read_monitor(cfg)
        self.assertEqual(rows[0]["probe/ef_ridge_mae"], "nan")
        self.assertTrue(math.isfinite(float(rows[0]["rankme"])))

    def test_a_failing_monitor_does_not_stop_training(self):
        cfg = self.cfg()
        with mock.patch.object(mon.FeatureMonitor, "_encode_shard", side_effect=RuntimeError("boom")), \
                self.assertLogs(level="WARNING") as logs:
            self.run_trainer(cfg)
        self.assertTrue(os.path.exists(os.path.join(cfg["folder"], "latest.pth.tar")))
        self.assertTrue([line for line in logs.output if "Monitor encoding failed" in line])

    def test_placeholder_monitor_paths_are_refused(self):
        cfg = self.cfg(clips="/your_monitor/monitor_clips.csv")
        with self.assertRaisesRegex(ValueError, "placeholder"):
            self.run_trainer(cfg)

    def test_held_out_patients_in_the_monitor_clips_are_refused(self):
        from src.datasets.utils.exclusion_check import ExcludedPatientsError

        exclusion = os.path.join(self.tmp, "exclusion_patients.csv")
        write_lines(exclusion, ["patient_id,sources", "p3,test"])
        train_manifest = os.path.join(self.tmp, "train.csv")
        write_lines(train_manifest, ["/data/2020/p900/s900/a.mp4 0"])
        cfg = self.cfg()
        cfg["data"].update(exclusion_list=exclusion, datasets=[train_manifest])
        with self.assertRaises(ExcludedPatientsError):
            self.run_trainer(cfg)

    def test_collapse_alerts(self):
        cfg = self.cfg(monitor=False, epochs=3)
        cfg["optimization"]["ipe"] = 4
        cfg["diagnostics"]["collapse_guard"] = dict(enabled=True, start_step=0, max_clip_cosine=0.9, patience=3,
                                                    warn_after=1)
        real = train.teacher_student_diagnostics

        def collapsed(*args, **kwargs):
            return {**real(*args, **kwargs), "clip_cosine_last": 0.99, "effective_rank_last": 0.5}

        with mock.patch.object(train, "teacher_student_diagnostics", side_effect=collapsed), \
                mock.patch.object(train, "log_freq", 1):
            run = self.run_trainer(cfg)
        self.assertEqual([(a[0], a[2]) for a in run.alerts],
                         [("Representation collapse warning", "WARN"), ("Run stopped: representation collapse", "ERROR")])
        self.assertNotIn("/", run.alerts[1][1])


class TestRetrainConfigsMonitor(unittest.TestCase):

    def test_every_v2_config_loops_short_videos_and_asks_for_monitor_files(self):
        import yaml

        names = sorted(glob.glob(os.path.join(CONFIG_DIR, "*-v2-*.yaml")))
        # 12 video-only arms + the first arm with stills, each with its cooldown, + the stills arm's 2-GPU pair.
        self.assertEqual(len(names), 28)
        for name in names:
            with self.subTest(config=os.path.basename(name)):
                with open(name) as f:
                    cfg = yaml.safe_load(f)
                self.assertEqual(cfg["data"]["temporal_padding"], "cycle")
                self.assertEqual(cfg["data_aug"]["square"], "resize")  # the monitor clips get it too
                m = cfg["diagnostics"]["monitor"]
                self.assertTrue(m["enabled"])
                self.assertTrue(m["clips"].startswith("/your_monitor/") and m["labels"].startswith("/your_monitor/"))
                with self.assertRaisesRegex(ValueError, "placeholder"):
                    mon.MonitorConfig.from_config(m)
                ready = mon.MonitorConfig.from_config({**m, "clips": "/a.csv", "labels": "/b.csv"})
                self.assertEqual(ready.every_steps, 1000)
                self.assertEqual(CollapseGuard.from_config(cfg["diagnostics"]["collapse_guard"]).warn_after, 10)


if __name__ == "__main__":
    unittest.main()
