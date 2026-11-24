# tests/models/test_view_classifier_s5.py

"""Snapshot s5 of the view classifier on CPU with synthetic data: one pool of several upload batches, readability
found by arm B's own decode (no token cache), the training support gate, the pseudo-off pool stage, the old-vs-new
comparison, and archive inference with the 27-class list and the model tag."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
import yaml

from evals.view_classifier import classes as vc
from evals.view_classifier import infer_archive as ia
from evals.view_classifier import mvit
from evals.view_classifier import old_vs_new as ovn
from evals.view_classifier import prepare
from tests.models.test_view_classifier_arm_b_input import write_video
from tests.models.test_view_classifier_infer_archive import fake_loader
from tests.models.test_view_classifier_training import synthetic_run

FOUR = {"SUBCOSTAL_4C": "SUBCOSTAL", "SUBCOSTAL_IVC": "SUBCOSTAL", "PLAX_ZOOM_MV": "PLAX_ZOOM", "AORTA_ASC": "PLAX"}
S5 = dict({c: vc.PARENT[c] for c in vc.NEW_CLASSES}, **FOUR)          # config_s5.yaml's 27 classes, in its order
S5_MERGE = {"RVOT": "PSAX_AV", "A4C_RV": "A4C"}


def dump(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


class TestSupportGate(unittest.TestCase):

    def test_gate(self):
        cfg = {"classes": S5, "label_merge": S5_MERGE}
        self.assertEqual(vc.support_gate(cfg, {}), (None, []))             # unset: s1-s4 unchanged
        vc.check_support(cfg, {})
        cfg["train_min_support"] = 10
        counts = dict({c: 10 for c in S5}, AORTA_ASC=3, PLAX_ZOOM_MV=0, OTHER=9)
        self.assertEqual(vc.support_gate(cfg, counts), (10, ["OTHER", "PLAX_ZOOM_MV", "AORTA_ASC"]))
        with self.assertRaises(vc.SupportError) as caught:
            vc.check_support(cfg, counts)
        text = str(caught.exception)
        self.assertIn("AORTA_ASC: 3", text)
        self.assertIn("add `AORTA_ASC: PLAX` to `label_merge`", text)
        self.assertIn("add `PLAX_ZOOM_MV: PLAX_ZOOM` to `label_merge`", text)
        self.assertIn("OTHER: 9 (no parent class to fold it into", text)
        vc.check_support(cfg, dict(counts, AORTA_ASC=10, PLAX_ZOOM_MV=12, OTHER=40))
        folded = {"classes": {c: p for c, p in S5.items() if c != "AORTA_ASC"},     # the suggested edit is valid
                  "label_merge": dict(S5_MERGE, AORTA_ASC="PLAX")}
        self.assertEqual(vc.label_merge(folded)["AORTA_ASC"], "PLAX")
        for bad in (0, True, "10", 2.5):
            with self.assertRaises(ValueError):
                vc.support_gate(dict(cfg, train_min_support=bad), counts)


def two_batches(root, first=40):
    """synthetic_run split into two picked lists (no pool_clips.csv), the export with a `batch` column."""
    cfg, path = synthetic_run(root)
    inputs = cfg["paths"]["inputs"]
    pool = pd.read_csv(os.path.join(inputs, "pool_clips.csv"), dtype=str)
    os.remove(os.path.join(inputs, "pool_clips.csv"))
    lists = [os.path.join(root, f"picked_{b}.csv") for b in (1, 2)]
    pool.iloc[:first].to_csv(lists[0], index=False)
    pool.iloc[first:].to_csv(lists[1], index=False)
    export = pd.read_csv(cfg["paths"]["labels"], dtype=str, keep_default_na=False)
    export["batch"] = ["1" if i < first else "2" for i in range(len(export))]
    export.to_csv(cfg["paths"]["labels"], index=False)
    cfg["paths"]["pool"] = lists
    cfg["label_batches"] = [1, 2]
    dump(cfg, path)
    return cfg, path, lists


class TestTwoBatches(unittest.TestCase):

    def test_folds_from_two_picked_lists(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, path, lists = two_batches(root)
            prepare.main(["folds", "--config", path])
            folds = pd.read_csv(cfg["paths"]["folds"], dtype=str)
            self.assertEqual(len(folds), 60)
            self.assertEqual(folds.batch.value_counts().to_dict(), {"1": 40, "2": 20})
            runs = os.path.dirname(cfg["paths"]["folds"])
            record = json.load(open(os.path.join(runs, "folds.json")))
            self.assertEqual(record["per_batch"], {"1": 40, "2": 20})
            self.assertEqual(record["readable_check"], "token_cache")
            by_batch = pd.read_csv(os.path.join(runs, "class_by_batch.csv"), index_col=0)
            self.assertEqual(list(by_batch.columns), ["batch_1", "batch_2", "total"])
            self.assertEqual(int(by_batch.total.sum()), 60)

    def test_batch_and_list_checks(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, path, lists = two_batches(root)
            export = pd.read_csv(cfg["paths"]["labels"], dtype=str, keep_default_na=False)
            export.loc[0, "batch"] = "2"                                   # a label of list 1 said to be batch 2
            export.to_csv(cfg["paths"]["labels"], index=False)
            with self.assertRaisesRegex(ValueError, "another batch"):
                prepare.main(["check", "--config", path])
            export.loc[0, "batch"] = "1"
            export.to_csv(cfg["paths"]["labels"], index=False)
            second = pd.read_csv(lists[1], dtype=str)
            pd.concat([second, pd.read_csv(lists[0], dtype=str).head(1)]).to_csv(lists[1], index=False)
            with self.assertRaisesRegex(ValueError, "two picked lists"):
                prepare.main(["check", "--config", path])
            second.assign(batch="2").to_csv(lists[1], index=False)
            with self.assertRaisesRegex(ValueError, "own `batch` column"):
                prepare.main(["check", "--config", path])

    def test_gate_stops_folds_before_writing(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, path, _ = two_batches(root)
            cfg["train_min_support"] = 1                     # the synthetic labels use 4 of the 23 classes
            dump(cfg, path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                prepare.main(["check", "--config", path])    # check reports, never raises on the gate
            self.assertIn("train_min_support: FAILS", out.getvalue())
            self.assertIn("batch_1", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(vc.SupportError):
                prepare.main(["folds", "--config", path])
            self.assertFalse(os.path.exists(os.path.dirname(cfg["paths"]["folds"])))

    def test_readable_check_by_decoding_and_pseudo_off(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, path, _ = two_batches(root)
            bad = "/clips/62.mp4"                            # the clip the synthetic cache lists as unreadable
            cfg["readable_check"] = "decode"
            cfg["paths"]["token_cache"] = None
            dump(cfg, path)
            calls = []

            def fake(ids, data_cfg, workers):
                calls.append((len(list(ids)), workers))
                return [bad]
            with mock.patch.object(mvit, "unreadable_clips", fake):
                with contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(ValueError, "pseudo-labels need"):   # candidates, pseudo enabled
                    prepare.main(["folds", "--config", path, "--workers", "3"])
                self.assertFalse(os.path.exists(os.path.dirname(cfg["paths"]["folds"])))   # nothing written
                self.assertEqual(calls, [])                                          # refused before decoding
                cfg["pseudo"]["enabled"] = False
                dump(cfg, path)
                prepare.main(["folds", "--config", path, "--workers", "3"])
            self.assertEqual(calls[-1], (61, 3))
            runs = os.path.dirname(cfg["paths"]["folds"])
            self.assertEqual(list(pd.read_csv(os.path.join(runs, "unreadable.csv")).clip_id), [bad])
            drops = dict(pd.read_csv(os.path.join(runs, "label_drops.csv")).itertuples(index=False))
            self.assertEqual(drops["unreadable_video"], 1)
            self.assertEqual(len(pd.read_csv(cfg["paths"]["folds"])), 60)
            pseudo = pd.read_csv(cfg["paths"]["pseudo_labels"])
            self.assertEqual((len(pseudo), list(pseudo.columns)), (0, prepare.PSEUDO_COLUMNS))
            self.assertEqual(json.load(open(os.path.join(runs, "folds.json")))["readable_check"], "decode")

    def test_unreadable_clips_decodes_with_the_arm_input(self):
        with tempfile.TemporaryDirectory() as root:
            ok = [os.path.join(root, f"v{i}.avi") for i in range(2)]
            for i, p in enumerate(ok):
                write_video(p, 10 + 10 * i, seed=i)
            missing = os.path.join(root, "missing.avi")
            data = {"preprocessing": "full_squash_aa", "frame_read": "echoprime", "resolution": 32}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(mvit.unreadable_clips(ok + [missing, ok[0]], data, workers=0), [missing])


class TestPoolStageTwoBatches(unittest.TestCase):

    def test_pool_without_pseudo_labels(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as root:
            rows = [{"patient_id": f"{1000 + i}", "study_id": f"s{i}", "split": "train",
                     "view": ("A4C", "PSAX", "OTHER")[i % 3], "video_path": f"/mp4/{i}.mp4",
                     "dicom_path": f"/dcm/{i}.dcm", "acq_category": "bmode", "acq_confidence": "header",
                     "acq_vendor_validated": True, "n_frames": 30} for i in range(12)]
            videos = pd.DataFrame(rows)
            videos.to_parquet(os.path.join(root, "videos.parquet"))
            master = pd.DataFrame(rng.dirichlet(np.ones(len(vc.OLD_CLASSES)), len(videos)),
                                  columns=list(vc.OLD_CLASSES)).astype("float32")
            master.insert(0, "dcm_path", videos.dicom_path)
            master.to_parquet(os.path.join(root, "master.parquet"))
            picked = videos.assign(global_key=[f"k{i}" for i in range(12)])
            lists = [os.path.join(root, "p1.csv"), os.path.join(root, "p2.csv")]
            picked.head(4).to_csv(lists[0], index=False)
            picked.iloc[4:6].to_csv(lists[1], index=False)
            videos[["patient_id", "split"]].to_csv(os.path.join(root, "splits.csv"), index=False)
            with open(os.path.join(root, "mapping.json"), "w") as f:
                json.dump({str(i): c for i, c in enumerate(vc.OLD_CLASSES)}, f)
            cfg = {"paths": {"inputs": os.path.join(root, "inputs"),
                             "class_mapping": os.path.join(root, "mapping.json"),
                             "pool": lists, "patient_splits": os.path.join(root, "splits.csv"),
                             "videos": os.path.join(root, "videos.parquet"),
                             "master": os.path.join(root, "master.parquet")},
                   "pseudo": {"enabled": False, "threshold": 0.9, "per_class": 100, "exclude_classes": []}}
            path = os.path.join(root, "config.yaml")
            dump(cfg, path)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare.main(["pool", "--config", path])
            inputs = cfg["paths"]["inputs"]
            pool = pd.read_csv(os.path.join(inputs, "pool_clips.csv"), dtype=str)
            self.assertEqual(list(pool.batch), ["1"] * 4 + ["2"] * 2)
            self.assertEqual(len(pd.read_csv(os.path.join(inputs, "pseudo_candidates.csv"))), 0)
            probs = pd.read_csv(os.path.join(inputs, "pool_old_probs.csv"))
            self.assertEqual(list(probs.global_key), [f"k{i}" for i in range(6)])
            self.assertAlmostEqual(float(probs.p_OTHER[2]), float(master.OTHER[2]), places=5)
            self.assertEqual(len(pd.read_csv(os.path.join(inputs, "cache_clips.csv"))), 6)
            summary = json.load(open(os.path.join(inputs, "pool.json")))
            self.assertEqual(summary["pool_per_batch"], {"1": 4, "2": 2})


# Old-vs-new: (pool view = old prediction, human label, prefill, raw answer, batch, new prediction).
CLIPS = [("OTHER", "OTHER", "OTHER", "OTHER", "1", "OTHER"),
         ("OTHER", "A4C", "OTHER", "A4C", "1", "A4C"),
         ("OTHER", "SUBCOSTAL_IVC", "OTHER", "SUBCOSTAL_IVC", "1", "SUBCOSTAL"),
         ("PSAX", "PSAX_MID", "PSAX", "PSAX_MID", "1", "PSAX_BASAL"),
         ("PSAX_AV", "PSAX_AV", "PSAX_AV", "RVOT", "1", "OTHER"),
         ("A4C", "A4C", "A4C", "A4C", "2", "A4C"),
         ("PLAX_ZOOM", "PLAX_ZOOM_MV", "PLAX_ZOOM", "PLAX_ZOOM_MV", "2", "PLAX_ZOOM_MV")]


def comparison_run(root):
    names = list(S5)
    n = len(CLIPS)
    keys = [f"k{i}" for i in range(n)]
    folds = pd.DataFrame({"clip_id": [f"/v/{i}.mp4" for i in range(n)], "patient_id": [f"p{i}" for i in range(n)],
                          "global_key": keys, "label": [c[1] for c in CLIPS],
                          "y": [names.index(c[1]) for c in CLIPS], "fold": np.arange(n) % 5,
                          "predicted_view": [c[2] for c in CLIPS], "human_view": [c[3] for c in CLIPS],
                          "batch": [c[4] for c in CLIPS], "pool_view": [c[0] for c in CLIPS],
                          "acq_category": "bmode"})
    runs = os.path.join(root, "runs", "s5")
    os.makedirs(os.path.join(runs, "arm_b", "pseudo_off"))
    folds.to_csv(os.path.join(runs, "folds.csv"), index=False)
    p = np.full((n, len(names)), 0.1 / (len(names) - 1))
    for i, c in enumerate(CLIPS):
        p[i, names.index(c[5])] = 0.9
    oof = pd.concat([folds[["clip_id", "fold", "y"]], pd.DataFrame(p, columns=[f"p_{c}" for c in names])], axis=1)
    oof.to_csv(os.path.join(runs, "arm_b", "pseudo_off", "oof_predictions.csv"), index=False)
    inputs = os.path.join(root, "inputs")
    os.makedirs(inputs)
    q = np.full((n, len(vc.OLD_CLASSES)), 0.1 / (len(vc.OLD_CLASSES) - 1))
    for i, c in enumerate(CLIPS):
        q[i, vc.OLD_CLASSES.index(c[0])] = 0.9
    pd.concat([pd.DataFrame({"global_key": keys}), pd.DataFrame(q, columns=[f"p_{c}" for c in vc.OLD_CLASSES])],
              axis=1).to_csv(os.path.join(inputs, "pool_old_probs.csv"), index=False)
    with open(os.path.join(inputs, "archive_counts.json"), "w") as f:
        json.dump({"all_splits": {c: 100 for c in vc.OLD_CLASSES}}, f)
    export = folds[["global_key", "patient_id", "predicted_view", "human_view", "batch"]].assign(label_status="done")
    extra = pd.DataFrame({"global_key": ["k7", "k8"], "patient_id": ["p7", "p8"], "predicted_view": ["A4C", "A4C"],
                          "human_view": ["UNSURE", ""], "batch": ["2", "2"], "label_status": ["done", "unlabelled"]})
    labels = os.path.join(root, "labels.csv")
    pd.concat([export, extra], ignore_index=True).to_csv(labels, index=False)
    cfg = {"name": "synthetic s5", "classes": S5, "label_merge": S5_MERGE, "label_batches": [1, 2],
           "paths": {"folds": os.path.join(runs, "folds.csv"), "runs": runs, "inputs": inputs, "labels": labels},
           "report": {"min_class_support": 2, "bootstrap": 50, "seed": 0}}
    path = os.path.join(root, "config.yaml")
    dump(cfg, path)
    return cfg, path


class TestOldVsNew(unittest.TestCase):

    def test_counts(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, path = comparison_run(root)
            out = os.path.join(root, "cmp")
            with contextlib.redirect_stdout(io.StringIO()):
                ovn.main(["--config", path, "--out", out])
            rates = pd.read_csv(os.path.join(out, "rates.csv"))
            self.assertEqual(sorted(set(rates.subset)), ["all", "batch_1", "batch_2"])
            r = rates.set_index(["subset", "quantity"])
            other = r.loc[("all", "predicted OTHER")]
            self.assertEqual((other.n, other.human_other, other.old_count, other.new_count), (7, 1, 3, 2))
            self.assertAlmostEqual(other.new_minus_old, -1 / 7)
            # archive weights: 5 old views present, equal archive shares -> OTHER's three clips count as one view
            self.assertAlmostEqual(other.old_archive, 0.2)
            self.assertAlmostEqual(other.new_archive, (7 / 60 + 7 / 20) / 1.75)
            self.assertEqual(r.loc[("all", "error, 20 classes")].old_count, 2)
            self.assertEqual(r.loc[("all", "error, 20 classes")].new_count, 1)
            self.assertEqual(r.loc[("all", "error, new classes")].new_count, 3)
            self.assertTrue(np.isnan(r.loc[("all", "error, new classes")].old_count))
            self.assertEqual(r.loc[("all", "predicted OTHER, human not OTHER")].old_count, 2)
            self.assertEqual(r.loc[("batch_2", "predicted OTHER")].n, 2)
            pre = pd.read_csv(os.path.join(out, "prefill.csv")).set_index("subset").loc["all"]
            self.assertEqual((pre.done_rows, pre.not_prefilled, pre.prefilled), (8, 1, 7))
            self.assertEqual((pre.kept, pre.changed, pre.changed_same_parent, pre.changed_other_parent, pre.unsure),
                             (2, 4, 2, 2, 1))
            outcome = pd.read_csv(os.path.join(out, "by_prefill_outcome.csv")).set_index("outcome")
            self.assertEqual(list(outcome.n), [2, 4, 1])
            self.assertAlmostEqual(outcome.loc["changed", "old_accuracy_20"], 0.5)
            self.assertAlmostEqual(outcome.loc["kept", "old_accuracy_20"], 1.0)
            view = pd.read_csv(os.path.join(out, "per_view.csv")).set_index(["granularity", "class"])
            self.assertAlmostEqual(view.loc[("new", "A4C"), "old_agree"], 0.5)
            self.assertAlmostEqual(view.loc[("new", "A4C"), "new_agree"], 1.0)
            self.assertTrue(np.isnan(view.loc[("new", "SUBCOSTAL_IVC"), "old_agree"]))
            self.assertEqual(view.loc[("new", "SUBCOSTAL_IVC"), "new_wrong_top"], "SUBCOSTAL 1")
            self.assertAlmostEqual(view.loc[("old", "SUBCOSTAL"), "new_agree"], 1.0)
            cross = pd.read_csv(os.path.join(out, "old_x_new.csv"), index_col=0)
            self.assertEqual(int(cross.loc["PSAX_AV", "OTHER"]), 1)
            text = open(os.path.join(out, "old_vs_new.md")).read()
            self.assertIn("Anchoring", text)
            self.assertIn("Sampling", text)
            for name in os.listdir(out):                    # aggregates only: no clip path or patient
                body = open(os.path.join(out, name)).read()
                self.assertNotIn("/v/", body)
                self.assertNotIn("p3", body)

    def test_refuses_an_incomplete_run(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, path = comparison_run(root)
            oof = os.path.join(cfg["paths"]["runs"], "arm_b", "pseudo_off", "oof_predictions.csv")
            pd.read_csv(oof).head(3).to_csv(oof, index=False)
            with self.assertRaisesRegex(ValueError, "predicts 3 of 7"):
                ovn.main(["--config", path, "--out", os.path.join(root, "cmp")])


class TestArchive27(unittest.TestCase):
    """Archive inference with s5's 27 classes: the plan, the model tag on every row, resuming, the merge."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.root = self.tmp.name
        self.videos = []
        for i in range(4):
            path = os.path.join(root, "videos", f"c{i}.avi")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_video(path, 12 + 6 * i, seed=i)
            self.videos.append(path)
        self.manifest = os.path.join(root, "videos.parquet")
        pd.DataFrame({"video_path": self.videos}).to_parquet(self.manifest, index=False)
        runs = os.path.join(root, "exp", "runs", "s5")
        self.final = os.path.join(runs, "arm_b", "pseudo_off", "fold_final", "model.pt")
        os.makedirs(os.path.dirname(self.final))
        torch.save({"state_dict": {}, "hp": {"lr": 1e-5}, "classes": list(S5)}, self.final)
        self.cfg = {"paths": {"runs": runs, "view_classifier": "unused"}, "classes": S5, "label_merge": S5_MERGE,
                    "arm_b": {"channel_order": "rgb",
                              "data": {"frames_per_clip": 16, "frame_step": 2, "resolution": 32,
                                       "preprocessing": "full_squash_aa", "frame_read": "echoprime"}}}
        self.config = os.path.join(root, "config.yaml")
        dump(self.cfg, self.config)
        self.out = os.path.join(root, "archive")

    def tearDown(self):
        self.tmp.cleanup()

    def stream(self, j, n):
        ia.run(ia.argparse.Namespace(out=self.out, stream=j, streams=n, device="cpu", workers=0, batch=2),
               model_loader=fake_loader)

    def test_plan_run_resume_merge(self):
        with contextlib.redirect_stdout(io.StringIO()):
            ia.main(["plan", "--config", self.config, "--manifest", self.manifest, "--out", self.out, "--shards", "2"])
        record, _ = ia.read_plan(self.out)
        self.assertEqual(record["classes"], list(S5))
        sha = ia.file_sha256(self.final)
        self.assertEqual(record["model_tag"], f"exp/s5/arm_b/pseudo_off/27cls/{sha[:12]}")
        with contextlib.redirect_stdout(io.StringIO()):
            self.stream(0, 2)
            shard = pd.read_parquet(ia.shard_path(self.out, 0))
            self.assertEqual(list(shard.columns), ["video_path", "readable", "top_view", "top_prob", "view",
                                                   "view_prob", "view_model"] + [f"p_{c}" for c in S5])
            self.assertTrue((shard.view_model == record["model_tag"]).all())
            mtime = os.path.getmtime(ia.shard_path(self.out, 0))
            self.stream(0, 1)                                   # resumes: shard 0 kept, shard 1 written
            self.assertEqual(os.path.getmtime(ia.shard_path(self.out, 0)), mtime)
            ia.main(["merge", "--out", self.out])
        pred = pd.read_parquet(os.path.join(self.out, "predictions.parquet"))
        self.assertEqual(sorted(pred.video_path), sorted(self.videos))
        np.testing.assert_allclose(pred[[f"p_{c}" for c in S5]].sum(axis=1), 1.0, rtol=1e-5)
        merged = json.load(open(os.path.join(self.out, "merge.json")))
        self.assertEqual((merged["model_tag"], len(merged["classes"])), (record["model_tag"], 27))
        other = shard.assign(view_model="exp/s4/arm_b/pseudo_off/23cls/000000000000")
        other.to_parquet(ia.shard_path(self.out, 0), index=False)
        with self.assertRaisesRegex(ValueError, "another model"):
            ia.main(["merge", "--out", self.out])

    def test_loads_a_27_class_final_model(self):
        names, parent = vc.from_config(self.cfg)
        original = mvit.build_mvit(len(vc.OLD_CLASSES))
        model = mvit.build_mvit(len(vc.OLD_CLASSES))
        model.head[1] = mvit.extend_head(model.head[1], vc.OLD_CLASSES, names, parent)
        torch.save({"state_dict": model.state_dict(), "hp": {"lr": 1e-5}, "classes": list(names)}, self.final)
        with contextlib.redirect_stdout(io.StringIO()):
            ia.main(["plan", "--config", self.config, "--manifest", self.manifest, "--out", self.out])
        with mock.patch.object(mvit, "load_original", lambda *a, **k: original):
            got, _ = ia.load_model(ia.read_plan(self.out)[0], torch.device("cpu"))
        self.assertEqual(got.head[1].out_features, 27)
        torch.testing.assert_close(got.head[1].weight, model.head[1].weight)
        j = list(names).index
        torch.testing.assert_close(got.head[1].weight[j("AORTA_ASC")], got.head[1].weight[j("PLAX")])


if __name__ == "__main__":
    unittest.main()
