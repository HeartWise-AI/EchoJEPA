# tests/utils/test_study_probe_smoke.py

"""An end-to-end smoke run of the study-level multi-task probe on CPU: tiny real videos in a long
manifest (several videos per study, a study without one target, a study with one unreadable
video), a tiny V-JEPA 2.1 encoder, two epochs with two probes, a resume, and the test. Run twice
with the same seed, it gives the same probe and the same numbers."""

import contextlib
import copy
import hashlib
import json
import os
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

from app.vjepa_2_1.utils import init_video_model
from evals.study_multitask_frozen import eval as probe
from src.datasets.study_bags import choose_bag, evaluation_rng, training_rng
from src.datasets.video_study_dataset import VideoStudyDataset
from src.models.radar.routing import DEFAULT_ROUTING, load_routing
from tests.utils.test_probe_wandb import GRID, Interrupted
from tests.utils.test_vjepa_2_1_eval_encoder import OPTIONS
from tests.utils.test_vjepa_2_1_utils import QuietLogs

FRAMES, CROP = 4, 32
# (split, EF, AS present, videos) of each study.
STUDIES = [("train", 35, 1, 3), ("train", 50, 0, 2), ("train", 60, 0, 4), ("train", 65, 1, 1),
           ("train", 40, 0, 3), ("train", 55, 1, 2),
           ("val", 35, 1, 2), ("val", 55, 0, 3), ("val", None, 0, 2),
           ("test", 30, 1, 2), ("test", 55, 0, 1), ("test", 60, None, 3)]
RAN = []  # calls made by unpickling a `RunsOnLoad`.


def mark_ran():
    RAN.append(True)


class RunsOnLoad:
    """Unpickling it calls `mark_ran`: the shape of a checkpoint that runs code when it is read."""

    def __reduce__(self):
        return mark_ran, ()


def stop_after(epochs, train_one_epoch):
    """`train_one_epoch`, raising `Interrupted` when training epoch `epochs + 1` would start."""
    started = []

    def wrapped(**kwargs):
        if len(started) == epochs:
            raise Interrupted
        started.append(True)
        return train_one_epoch(**kwargs)

    return wrapped


def write_video(path, brightness, frames=12, fps=8):
    import cv2

    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (CROP, CROP))
    for i in range(frames):
        writer.write(np.full((CROP, CROP, 3), (brightness + 3 * i) % 256, np.uint8))
    writer.release()


class TestStudyProbeSmoke(QuietLogs):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = tmp.name
        rows = []
        for s, (split, ef, as_present, videos) in enumerate(STUDIES):
            for v in range(videos):
                path = os.path.join(cls.tmp, "videos", f"s{s}", f"{v:04d}.mp4")
                if (s, v) == (7, 2):  # an unreadable validation video: its slot is padded.
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "wb") as f:
                        f.write(b"broken")
                else:
                    write_video(path, brightness=2 * (ef or 50) + 20 * v)
                rows.append({"video_path": path, "study_id": f"s{s}", "patient_id": f"p{s}", "view": "A4C" if v % 2 == 0 else "A2C",
                             "split": split, "lvef": ef, "as_present": None if as_present is None else
                             ("yes" if as_present else "no")})
        cls.manifest = os.path.join(cls.tmp, "videos.csv")
        pd.DataFrame(rows).to_csv(cls.manifest, index=False)

        torch.manual_seed(0)
        encoder, _ = init_video_model(
            torch.device("cpu"), model_name="vit_tiny", crop_size=CROP, max_num_frames=FRAMES, pred_depth=4,
            pred_embed_dim=96, use_mask_tokens=True, return_all_tokens=True, **OPTIONS,
        )
        cls.checkpoint = os.path.join(cls.tmp, "encoder.pth.tar")
        torch.save({"target_encoder": {f"module.{k}": v for k, v in encoder.state_dict().items()}}, cls.checkpoint)

    def config(self, folder, pooling_mode="attentive", selection="weighted_loss", view_embedding=False,
               trainable_blocks=0):
        return {
            "folder": folder, "tag": "study", "num_workers": 0, "resume_checkpoint": True, "meta": {"seed": 0},
            "experiment": {
                "data": {"data_filename": self.manifest, "split_column": "split", "groupby_column": "study_id",
                         "num_videos": 3, "shuffle_videos": True, "num_clips_per_video": 1,
                         "frames_per_clip": FRAMES, "frame_step": 2, "resolution": CROP, "view_column": "view",
                         "view_labels_map": {"A4C": 0, "A2C": 1} if view_embedding else None},
                "encoder": {"trainable_blocks": trainable_blocks, "lr": 1e-4, "weight_decay": 0.01},
                "classifier": {"pooling_mode": pooling_mode, "num_heads": 4, "num_probe_blocks": 1,
                               "use_view_embedding": view_embedding,
                               "target_label": ["lvef", "as_present"],
                               "head_task": {"lvef": "regression", "as_present": "binary"},
                               "head_weights": {"lvef": 1.0, "as_present": 0.5},
                               "labels_map": {"as_present": {"no": 0, "yes": 1}}},
                "evaluation": {"selection": selection},
                "optimization": {"batch_size": 2, "num_epochs": 2, "use_bfloat16": False,
                                 "multihead_kwargs": GRID[:1] if trainable_blocks else GRID},
            },
            "model_kwargs": {
                "checkpoint": self.checkpoint,
                "module_name": "evals.video_classification_frozen.modelcustom.vjepa_2_1_encoder",
                "pretrain_kwargs": {"encoder": {"model_name": "vit_tiny", "checkpoint_key": "target_encoder",
                                                **OPTIONS}},
                "wrapper_kwargs": {},
            },
        }

    @contextlib.contextmanager
    def on_cpu(self):
        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch.object(probe.mp, "set_start_method"):
            yield

    def folder(self, cfg):
        return os.path.join(cfg["folder"], probe.EVAL_NAME, cfg["tag"])

    def train_and_test(self, name, **options):
        cfg = self.config(os.path.join(self.tmp, name), **options)
        with self.on_cpu():
            probe.main(dict(cfg))
            probe.main(dict(cfg, test_only=True))
        with open(os.path.join(self.folder(cfg), "test_metrics.json")) as f:
            result = json.load(f)
        best = torch.load(os.path.join(self.folder(cfg), "best.pt"), map_location="cpu", weights_only=False)
        return cfg, result, best

    def test_the_probe_runs_end_to_end_and_repeats_exactly(self):
        cfg, first, first_best = self.train_and_test("first")
        _, second, second_best = self.train_and_test("second")

        # Every study is scored once; a study without a target is left out of that head only.
        self.assertEqual((first["test"]["studies"], first["test"]["failed"]), (3, 0))
        self.assertEqual((first["test"]["heads"]["lvef"]["n"], first["test"]["heads"]["as_present"]["n"]), (3, 2))
        self.assertEqual((first["val"]["heads"]["lvef"]["n"], first["val"]["heads"]["as_present"]["n"]), (2, 3))
        for key in ("mae", "rmse", "pearson_r", "loss"):
            self.assertIn(key, first["test"]["heads"]["lvef"])
        for key in ("auroc", "auprc", "acc", "loss"):
            self.assertIn(key, first["test"]["heads"]["as_present"])
        self.assertEqual(first["run_info"]["parameters"]["probes"], len(GRID))
        self.assertEqual(first["run_info"]["splits"]["train"]["studies"], 6)
        self.assertEqual(first["run_info"]["splits"]["train"]["selection"], probe.SELECTION["random"])
        self.assertEqual(first["run_info"]["splits"]["val"]["selection"], probe.SELECTION["seeded_random"])
        # The train split's statistics normalize the EF head.
        train_ef = [ef for split, ef, _, _ in STUDIES if split == "train"]
        self.assertAlmostEqual(first["normalization"]["lvef"]["mean"], float(np.mean(train_ef)))
        self.assertAlmostEqual(first["normalization"]["lvef"]["std"], float(np.std(train_ef)))

        folder = self.folder(cfg)
        predictions = pd.read_csv(os.path.join(folder, "test_predictions.csv"))
        self.assertEqual(list(predictions.study_id), ["s10", "s11", "s9"])
        self.assertEqual(list(predictions.columns), ["study_id", "lvef_label", "lvef_prediction", "as_present_label",
                                                     "as_present_prediction"])
        self.assertTrue(((predictions.as_present_prediction >= 0) & (predictions.as_present_prediction <= 1)).all())
        for name in ("params-probe.yaml", "run_info.json", "log_r0.csv", "latest.pt", "val_predictions.csv"):
            self.assertTrue(os.path.exists(os.path.join(folder, name)), name)

        # Same seed, same probe and the same numbers.
        for key in ("epoch", "probe", "val_score", "val", "test", "normalization"):
            self.assertEqual(json.dumps(first[key], sort_keys=True), json.dumps(second[key], sort_keys=True), key)
        for a, b in zip(first_best["probes"], second_best["probes"]):
            for name in a:
                self.assertTrue(torch.equal(a[name], b[name]), name)

        # The test runs once, and only with the data the probe was trained on.
        with self.on_cpu(), self.assertRaisesRegex(RuntimeError, "already been tested"):
            probe.main(dict(cfg, test_only=True))
        os.remove(os.path.join(folder, "test_metrics.json"))
        other = dict(cfg)
        other["experiment"] = {**cfg["experiment"], "data": {**cfg["experiment"]["data"], "num_videos": 2}}
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "num_videos"):
            probe.main(dict(other, test_only=True))

    def test_selected_scores_keep_both_fingerprints_and_earlier_protocols_are_refused(self):
        cfg = self.config(os.path.join(self.tmp, "fingerprints"))
        folder = self.folder(cfg)
        with self.on_cpu():
            probe.main(dict(cfg))
            probe.main(dict(cfg, val_only=True))
            probe.main(dict(cfg, test_only=True))
        best = torch.load(os.path.join(folder, "best.pt"), map_location="cpu", weights_only=False)
        for name in ("val_metrics.json", "test_metrics.json"):
            with open(os.path.join(folder, name)) as f:
                result = json.load(f)
            # The training provenance is the checkpoint's own (its GPU count included), kept apart from the scoring run's.
            self.assertEqual(json.dumps(result["training_fingerprint"], sort_keys=True),
                             json.dumps(best["fingerprint"], sort_keys=True), name)
            self.assertEqual(result["scoring_fingerprint"]["settings"]["protocol"], probe.PROTOCOL, name)
            # The validation split is read with the bags of training's validation: the selected score comes back.
            self.assertAlmostEqual(result["val"]["score"], best["best_score"], places=5, msg=name)
        # A probe trained under either protocol 2 (seeded bags with identifiers read with inferred types, or
        # identifiers read as text with `eval_videos` bags) is not resumed or tested.
        latest = torch.load(os.path.join(folder, "latest.pt"), map_location="cpu", weights_only=False)
        latest["fingerprint"]["settings"]["protocol"]["version"] = 2
        torch.save(latest, os.path.join(folder, "latest.pt"))
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "earlier protocol"):
            probe.main(dict(cfg))

    def test_a_resumed_probe_continues_as_an_uninterrupted_one(self):
        self.check_resume("", {})
        # Mixed bags: the per-bag coin comes from the same random stream, so a resume repeats it too.
        mixed = self.check_resume("mixed-", {"sampling_mode": "mixed", "filler_families": ["A2C"]})
        self.assertEqual(mixed["fingerprint"]["settings"]["data"]["sampling_mode"], "mixed")

    def check_resume(self, prefix, data):
        def train(name, interrupt):
            cfg = self.config(os.path.join(self.tmp, prefix + name))
            cfg["experiment"]["data"].update(data)
            with self.on_cpu():
                if interrupt:  # killed after epoch 1, then the same command again
                    with mock.patch.object(probe, "train_one_epoch",
                                           side_effect=stop_after(1, probe.train_one_epoch)), \
                            self.assertRaises(Interrupted):
                        probe.main(dict(cfg))
                probe.main(dict(cfg))
            with open(os.path.join(self.folder(cfg), "log_r0.csv")) as f:
                log = f.read()
            return log, torch.load(os.path.join(self.folder(cfg), "latest.pt"), map_location="cpu",
                                   weights_only=False)

        log, latest = train("uninterrupted", interrupt=False)
        resumed_log, resumed = train("resumed", interrupt=True)
        self.assertEqual(resumed_log, log)
        self.assertEqual(resumed["val_score_per_probe"], latest["val_score_per_probe"])
        for a, b in zip(latest["probes"], resumed["probes"]):
            for name in a:
                self.assertTrue(torch.equal(a[name], b[name]), name)
        return latest

    def test_other_pooling_modes_and_a_metric_selection(self):
        for mode, selection in (("mean", "lvef/mae"), ("attention", "as_present/auroc"), ("max", "weighted_loss")):
            _, result, best = self.train_and_test(f"{mode}-{selection.replace('/', '-')}", pooling_mode=mode,
                                                  selection=selection)
            self.assertEqual(result["selection"], selection)
            self.assertEqual(result["test"]["studies"], 3)
            if selection == "as_present/auroc":
                self.assertEqual(best["best_score"], -best["val"][best["best_probe"]]["heads"]["as_present"]["auroc"])

    def test_shared_studies_and_unreported_metrics_are_refused(self):
        table = pd.read_csv(self.manifest)
        leaked = table.copy()
        leaked.loc[leaked.study_id == "s6", "split"] = ["train", "val"]  # s6 has two videos.
        path = os.path.join(self.tmp, "leaked.csv")
        leaked.to_csv(path, index=False)
        cfg = self.config(os.path.join(self.tmp, "leaked"))
        cfg["experiment"]["data"]["data_filename"] = path
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "both the train and the val split"):
            probe.main(cfg)
        for selection, message in (("lvef/auroc", "regression head"), ("as_present/mae", "binary head"),
                                   ("lvef", "<head>/<metric>"), ("rvsp/mae", "target_label")):
            with self.on_cpu(), self.assertRaisesRegex(ValueError, message):
                probe.main(self.config(os.path.join(self.tmp, "bad-selection"), selection=selection))

    def test_probe_checkpoints_that_run_code_are_refused(self):
        folder = os.path.join(self.tmp, "untrusted")
        os.makedirs(folder)
        path = os.path.join(folder, "latest.pt")
        torch.save({"epoch": 2, "best_epoch": 2, "best_score": 0.0, "payload": RunsOnLoad()}, path)
        RAN.clear()
        # Resume, the finished check (--val_only, --test_only) and the selected probe all read with weights_only.
        with mock.patch("src.utils.checkpoint_loader.time.sleep"):
            for load in (lambda: probe.load_probe_checkpoint(path), lambda: probe.check_finished(folder, 2)):
                with self.assertRaises(pickle.UnpicklingError):
                    load()
        self.assertEqual(RAN, [])
        torch.load(path, weights_only=False)  # the same file, read the old way, runs its code.
        self.assertEqual(RAN, [True])

    def test_view_embedding_and_encoder_fine_tuning(self):
        cfg, result, best = self.train_and_test("finetune", view_embedding=True, trainable_blocks=1)
        self.assertEqual(result["run_info"]["parameters"]["encoder_trainable_blocks"], 1)
        self.assertGreater(result["run_info"]["parameters"]["encoder_trainable"], 0)
        self.assertEqual(result["run_info"]["parameters"]["probes"], 1)
        self.assertIsNotNone(best["encoder"])
        self.assertEqual(len(best["opt"]), 2)  # the probe's optimizer, then the encoder's.
        self.assertIn("view_embed.weight", best["probes"][0])
        self.assertEqual(tuple(best["probes"][0]["view_embed.weight"].shape)[0], 3)  # 2 views + PAD
        # The top block moved, the bottom block did not.
        initial = {k.removeprefix("module.").removeprefix("backbone."): v
                   for k, v in torch.load(self.checkpoint, map_location="cpu")["target_encoder"].items()}
        moved = {k: not torch.equal(v, initial[k.removeprefix("model.")])
                 for k, v in best["encoder"].items() if k.startswith("model.blocks.")}
        self.assertTrue(any(m for k, m in moved.items() if ".blocks.11." in k or k.startswith("model.blocks.1.")))
        self.assertFalse(any(m for k, m in moved.items() if k.startswith("model.blocks.0.")))
        # V-JEPA 2.1 has no `norm`: its output norm, norms_block[-1], trains with the top blocks; the others do not.
        norms = sorted({int(k.split(".")[2]) for k in best["encoder"] if k.startswith("model.norms_block.")})
        self.assertGreater(len(norms), 1)
        for i in norms:
            changed = not torch.equal(best["encoder"][f"model.norms_block.{i}.weight"], initial[f"norms_block.{i}.weight"])
            self.assertEqual(changed, i == norms[-1], f"norms_block.{i}")
        # Several probes cannot share a training encoder.
        other = self.config(os.path.join(self.tmp, "finetune-grid"), trainable_blocks=1)
        other["experiment"]["optimization"]["multihead_kwargs"] = GRID
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "one setting"):
            probe.main(other)

    def shared_bags_config(self, name, manifest):
        cfg = self.config(os.path.join(self.tmp, name))
        cfg["meta"]["seed"] = 4
        cfg["experiment"]["data"].update(data_filename=manifest, sampling_mode="shared_bags",
                                         routing=DEFAULT_ROUTING, eval_seed=5)
        cfg["experiment"]["evaluation"]["num_bags"] = 2
        return cfg

    def readable_manifest(self):
        """The manifest without its unreadable video, as a matched run's has to be."""
        path = os.path.join(self.tmp, "readable.csv")
        table = pd.read_csv(self.manifest, dtype=str)
        table[~table.video_path.str.endswith(os.path.join("s7", "0002.mp4"))].to_csv(path, index=False)
        return path

    def test_an_unreadable_clip_stops_a_shared_bag_run_through_the_real_decoder(self):
        with self.on_cpu(), self.assertRaisesRegex(RuntimeError, "a shared bag is read whole"):
            probe.main(dict(self.shared_bags_config("shared-broken", self.manifest)))

    def test_shared_bags_are_what_radar_reads_through_the_real_run(self):
        manifest = self.readable_manifest()
        cfg = self.shared_bags_config("shared", manifest)
        read, select = [], VideoStudyDataset.select

        def traced(dataset, paths, families=None, study_id=None):
            chosen = select(dataset, paths, families, study_id)
            bag = [paths[i] for i in chosen]
            read.append((dataset.training, dataset.epoch, dataset.eval_bag_index, study_id, bag))
            return chosen

        with self.on_cpu(), mock.patch.object(VideoStudyDataset, "select", traced):
            probe.main(dict(cfg))
        table = pd.read_csv(manifest, dtype=str)
        routing = load_routing()
        candidates = {s: list(zip(rows.video_path, rows.view)) for s, rows in table.groupby("study_id")}
        for training, epoch, bag, study, paths in read:
            rng = training_rng(4, epoch, study) if training else evaluation_rng(5, bag, study)
            self.assertEqual(paths, choose_bag(candidates[study], 3, "view_balanced", rng, routing.view_families))
        self.assertEqual({r[1] for r in read if r[0]}, {0, 1})
        self.assertEqual({r[2] for r in read if not r[0]}, {0, 1})
        with open(os.path.join(self.folder(cfg), "run_info.json")) as f:
            bags = json.load(f)["bags"]
        self.assertEqual({k: bags[k]["seed"] for k in ("train", "val")}, {"train": 4, "val": 5})
        self.assertEqual({k: bags[k]["registry_sha256"] for k in bags}, {k: routing.sha256 for k in ("train", "val")})

    def test_a_run_of_another_mode_records_no_bags_and_keeps_its_fingerprint_settings(self):
        cfg = self.config(os.path.join(self.tmp, "no-shared"))
        with self.on_cpu():
            probe.main(dict(cfg))
        with open(os.path.join(self.folder(cfg), "run_info.json")) as f:
            self.assertIsNone(json.load(f)["bags"])
        saved = torch.load(os.path.join(self.folder(cfg), "latest.pt"), map_location="cpu", weights_only=False)
        self.assertNotIn("bags", saved["fingerprint"]["settings"])

    def test_all_four_options_train_resume_and_score_selected_validation_without_test(self):
        cfg = self.config(os.path.join(self.tmp, "all-four"), view_embedding=True)
        cfg["experiment"]["classifier"].update(
            pooling_mode="hierarchical", query_mode="task", local_depth=1,
            local_num_queries=2, local_use_rope=True, view_dropout=0.2)
        cfg["experiment"]["data"].update(sampling_mode="view_balanced", eval_seed=13, num_clips_per_video=2,
                                            view_probability_columns={"A4C": "p4", "A2C": "p2"},
                                            acquisition_column="type", acquisition_labels_map={"bmode": 0, "color": 1})
        cfg["experiment"]["evaluation"]["num_bags"] = 2
        table = pd.read_csv(self.manifest)
        table["p4"] = np.where(table.view == "A4C", 0.9, 0.1)
        table["p2"] = 1 - table.p4
        table["type"] = np.where(table.view == "A4C", "bmode", "color")
        table["patient_id"] = "patient-" + table.study_id
        path = os.path.join(self.tmp, "soft-views.csv")
        table.to_csv(path, index=False)
        cfg["experiment"]["data"]["data_filename"] = path
        original_read = probe.read_split

        def no_test(data, split):
            self.assertNotEqual(split, "test")
            return original_read(data, split)

        with self.on_cpu(), mock.patch.object(probe, "read_split", side_effect=no_test):
            with mock.patch.object(probe, "train_one_epoch", side_effect=stop_after(1, probe.train_one_epoch)), \
                    self.assertRaises(Interrupted):
                probe.main(cfg)
            probe.main(cfg)
            probe.main(dict(cfg, val_only=True))
        folder = self.folder(cfg)
        self.assertFalse(os.path.exists(os.path.join(folder, "test_metrics.json")))
        with open(os.path.join(folder, "val_metrics.json")) as f:
            result = json.load(f)
        best = torch.load(os.path.join(folder, "best.pt"), weights_only=False)
        self.assertEqual(result["epoch"], best["best_epoch"])
        self.assertEqual(result["val"]["num_bags"], 2)
        self.assertTrue(np.isfinite(result["val"]["score"]))
        self.assertEqual(result["run_info"]["study_probe"]["query_mode"], "task")
        self.assertEqual(result["run_info"]["study_probe"]["token_grid"], [2, 2, 2])
        predictions = pd.read_csv(os.path.join(folder, "val_predictions.csv"))
        self.assertIn("lvef_bag_std", predictions)
        self.assertIn("as_present_bag_std", predictions)
        # filler_families is fingerprinted only when set: runs made before it existed keep their fingerprints.
        self.assertNotIn("filler_families", result["training_fingerprint"]["settings"]["data"])
        # Resume must reject changes in view conditioning, sampling, queries or local geometry.
        import copy
        for section, key, value in (("classifier", "view_dropout", 0.3), ("data", "eval_seed", 14),
                                    ("data", "filler_families", ["A2C"]),
                                    ("classifier", "query_mode", "shared"),
                                    ("classifier", "local_use_rope", False)):
            changed = copy.deepcopy(cfg)
            changed["experiment"][section][key] = value
            with self.on_cpu(), self.assertRaises((ValueError, RuntimeError)):
                probe.main(dict(changed, val_only=True))
        self.check_rescore(cfg, folder)

    def check_rescore(self, cfg, folder):
        """A rescore scores the selected probe with other evaluation bags into its own folder; the run's files stay."""
        import copy
        import hashlib

        def digests():
            return {name: hashlib.sha256(open(os.path.join(folder, name), "rb").read()).hexdigest()
                    for name in sorted(os.listdir(folder)) if os.path.isfile(os.path.join(folder, name))}

        before = digests()
        # The same bags: the run's own validation predictions, reproduced.
        same = os.path.join(self.tmp, "rescore-same")
        with self.on_cpu():
            probe.main(dict(cfg, val_only=True, rescore={"out": same}))
        pd.testing.assert_frame_equal(pd.read_csv(os.path.join(same, "val_predictions.csv")),
                                      pd.read_csv(os.path.join(folder, "val_predictions.csv")))
        with open(os.path.join(same, "val_metrics.json")) as f:
            self.assertEqual(json.load(f)["rescore"]["changed"], [])
        # Other bags, set in the rescore block only: one bag, random sampling, fixed bags. Validation is built
        # with them (its studies are too small for the bags themselves to differ); training and the run record
        # keep the run's settings; the changes are recorded.
        built = []
        real_dataset = probe.VideoStudyDataset

        def spy(*args, **kwargs):
            dataset = real_dataset(*args, **kwargs)
            built.append((dataset.training, dataset.selection, dataset.eval_seed, dataset.filler_families))
            return dataset

        with open(os.path.join(folder, "val_metrics.json")) as f:
            own = json.load(f)
        for name, bags, num_bags, expected, selection in (
                ("one-bag", {"num_bags": 1}, 1, ["num_bags"], ("view_balanced", 13, frozenset())),
                ("random", {"sampling_mode": "random", "eval_seed": 0}, 2, ["eval_seed", "sampling_mode"],
                 ("seeded_random", 0, frozenset())),
                ("fixed", {"sampling_mode": "fixed", "num_bags": 1}, 1, ["num_bags", "sampling_mode"],
                 ("fixed", 13, frozenset())),
                ("filler", {"filler_families": ["A2C"]}, 2, ["filler_families"],
                 ("view_balanced", 13, frozenset({"A2C"}))),
                ("mixed", {"sampling_mode": "mixed", "filler_families": ["A2C"]}, 2,
                 ["filler_families", "sampling_mode"], ("mixed", 13, frozenset({"A2C"})))):
            out = os.path.join(self.tmp, f"rescore-{name}")
            built.clear()
            with self.on_cpu(), mock.patch.object(probe, "VideoStudyDataset", side_effect=spy):
                probe.main(dict(cfg, val_only=True, rescore={"out": out, **bags}))
            self.assertEqual({b[1:] for b in built if not b[0]}, {selection})
            self.assertEqual({b[1:] for b in built if b[0]}, {("view_balanced", 13, frozenset())})
            with open(os.path.join(out, "val_metrics.json")) as f:
                result = json.load(f)
            self.assertTrue(np.isfinite(result["val"]["score"]))
            self.assertEqual(result["val"].get("num_bags", 1), num_bags)  # recorded only for several bags
            self.assertEqual(result["rescore"]["run_folder"], folder)
            self.assertEqual(result["rescore"]["changed"], expected)
            self.assertEqual(result["run_info"]["splits"]["train"], own["run_info"]["splits"]["train"])
            self.assertEqual(result["training_fingerprint"], own["training_fingerprint"])
            self.assertEqual(sorted(os.listdir(out)), ["val_metrics.json", "val_predictions.csv"])
            with self.on_cpu(), self.assertRaisesRegex(FileExistsError, "already exists"):
                probe.main(dict(cfg, val_only=True, rescore={"out": out, **bags}))
        self.assertEqual(digests(), before)
        # Anything the probe learned from is still checked; a rescore never scores the test split or
        # writes into the run folder.
        changed = copy.deepcopy(cfg)
        changed["experiment"]["data"]["num_videos"] += 1
        moved = copy.deepcopy(cfg)  # evaluation bags changed in the run's own settings, not in the rescore block
        moved["experiment"]["data"]["sampling_mode"] = "random"
        refused = ((changed, {"val_only": True, "rescore": {"out": os.path.join(self.tmp, "rescore-x")}}, ValueError),
                   (moved, {"val_only": True, "rescore": {"out": os.path.join(self.tmp, "rescore-x")}}, ValueError),
                   (cfg, {"val_only": True, "rescore": {"out": os.path.join(self.tmp, "rescore-x"),
                                                        "num_videos": 2}}, ValueError),
                   (cfg, {"val_only": True, "rescore": {"out": os.path.join(self.tmp, "rescore-x"),
                                                        "sampling_mode": "fixed"}}, ValueError),
                   (cfg, {"val_only": True, "rescore": {"out": os.path.join(self.tmp, "rescore-x"),
                                                        "sampling_mode": "random", "filler_families": ["A2C"]}},
                    ValueError),
                   (cfg, {"test_only": True, "rescore": {"out": os.path.join(self.tmp, "rescore-y")}}, ValueError),
                   (cfg, {"val_only": True, "rescore": {"out": os.path.join(folder, "inside")}}, ValueError),
                   (cfg, {"val_only": True, "rescore": {"out": "relative"}}, ValueError))
        for config, flags, error in refused:
            with self.on_cpu(), self.assertRaises(error):
                probe.main(dict(config, **flags))
        self.assertFalse(os.path.lexists(os.path.join(self.tmp, "rescore-x")))
        # An existing folder is refused, even one without val_metrics.json (predictions or a link inside stay as
        # they are); so is a folder that appears while the probe is scored, e.g. a second rescore to the same place.
        taken = os.path.join(self.tmp, "rescore-taken")
        os.makedirs(taken)
        os.symlink(os.path.join(folder, "val_predictions.csv"), os.path.join(taken, "val_predictions.csv"))
        with self.on_cpu(), self.assertRaisesRegex(FileExistsError, "already exists"):
            probe.main(dict(cfg, val_only=True, rescore={"out": taken}))
        late = os.path.join(self.tmp, "rescore-late")
        real_evaluate = probe.evaluate

        def appears(*args, **kwargs):
            os.makedirs(late, exist_ok=True)
            return real_evaluate(*args, **kwargs)

        with self.on_cpu(), mock.patch.object(probe, "evaluate", side_effect=appears), \
                self.assertRaises(FileExistsError):
            probe.main(dict(cfg, val_only=True, rescore={"out": late}))
        # A failed write leaves no folder and no partial files, so the same command can be rerun.
        failed = os.path.join(self.tmp, "rescore-failed")
        with self.on_cpu(), mock.patch.object(probe.os, "fdopen", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            probe.main(dict(cfg, val_only=True, rescore={"out": failed}))
        self.assertEqual([n for n in os.listdir(self.tmp) if n.startswith((".rescore", "rescore-failed"))], [])
        with self.on_cpu():
            probe.main(dict(cfg, val_only=True, rescore={"out": failed}))
        self.assertTrue(os.path.isfile(os.path.join(failed, "val_metrics.json")))
        self.assertEqual(os.listdir(late), [])
        self.assertEqual(digests(), before)
        self.check_external_rescore(cfg, folder, spy, built)
        self.assertEqual(digests(), before)

    def check_external_rescore(self, cfg, folder, spy, built):
        """`rescore.manifest` scores studies from elsewhere in place of validation, into a new folder. Here the
        validation videos under other study and patient ids, with one head's target absent everywhere."""
        manifest = pd.read_csv(cfg["experiment"]["data"]["data_filename"], dtype=str)
        external = manifest[manifest.split == "val"].drop(columns="split").copy()
        external["study_id"], external["patient_id"] = "ext-" + external.study_id, "ext-" + external.patient_id
        external["as_present"] = None
        external_path = os.path.join(self.tmp, "external.csv")
        external.to_csv(external_path, index=False)
        out = os.path.join(self.tmp, "rescore-external")
        with self.on_cpu():
            probe.main(dict(cfg, val_only=True, rescore={"out": out, "manifest": external_path}))
        self.assertEqual(sorted(os.listdir(out)), ["external_metrics.json", "external_predictions.csv"])
        with open(os.path.join(out, "external_metrics.json")) as f:
            result = json.load(f)
        self.assertNotIn("val", result)
        self.assertEqual(result["rescore"]["run_folder"], folder)
        self.assertEqual(result["rescore"]["external_manifest"]["file"], "external.csv")
        self.assertEqual(result["rescore"]["external_manifest"]["rows"], len(external))
        self.assertEqual(result["rescore"]["external_manifest"]["studies"], external.study_id.nunique())
        self.assertEqual(result["rescore"]["external_manifest"]["manifest_studies"], external.study_id.nunique())
        with open(external_path, "rb") as f:
            self.assertEqual(result["rescore"]["external_manifest"]["sha256"], hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(result["rescore"]["changed"], [])
        self.assertEqual(result["external"]["heads"]["as_present"]["n"], 0)
        self.assertEqual(result["external"]["num_bags"], 2)  # the run's validation bags
        # Bags are seeded by study id, so the predictions differ from validation's; every study is scored.
        scored = pd.read_csv(os.path.join(out, "external_predictions.csv"), dtype={"study_id": str})
        validation = pd.read_csv(os.path.join(folder, "val_predictions.csv"), dtype={"study_id": str})
        self.assertEqual(sorted(scored.study_id), sorted("ext-" + validation.study_id))
        self.assertTrue(np.isfinite(scored.lvef_prediction).all())
        self.assertTrue(np.isfinite(result["external"]["heads"]["lvef"]["mae"]))
        with self.on_cpu(), self.assertRaisesRegex(FileExistsError, "already exists"):
            probe.main(dict(cfg, val_only=True, rescore={"out": out, "manifest": external_path}))
        # The rescore's bag keys apply to the external studies as to validation; training keeps the run's bags.
        bagged = os.path.join(self.tmp, "rescore-external-random")
        built.clear()
        with self.on_cpu(), mock.patch.object(probe, "VideoStudyDataset", side_effect=spy):
            probe.main(dict(cfg, val_only=True, rescore={"out": bagged, "manifest": external_path,
                                                         "sampling_mode": "random", "eval_seed": 0, "num_bags": 1}))
        # Validation (only checked for overlap) keeps the run's bags; the external studies get the rescore's.
        self.assertEqual([b[1:] for b in built if not b[0]],
                         [("view_balanced", 13, frozenset()), ("seeded_random", 0, frozenset())])
        self.assertEqual({b[1:] for b in built if b[0]}, {("view_balanced", 13, frozenset())})
        with open(os.path.join(bagged, "external_metrics.json")) as f:
            bagged_result = json.load(f)
        self.assertEqual(bagged_result["rescore"]["changed"], ["eval_seed", "num_bags", "sampling_mode"])
        # One bag was scored, not the run's two: no bag count recorded, no bag spread in the predictions.
        self.assertNotIn("num_bags", bagged_result["external"])
        self.assertNotIn("lvef_bag_std", pd.read_csv(os.path.join(bagged, "external_predictions.csv")))
        # Refused, with nothing written: a manifest sharing a study or a patient with the probe's own splits, a
        # relative path, and a manifest without `rescore.out`.
        for column in ("study_id", "patient_id"):
            leaked = external.copy()
            leaked[column] = leaked[column].str.removeprefix("ext-")
            leaked_path = os.path.join(self.tmp, f"external-leak-{column}.csv")
            leaked.to_csv(leaked_path, index=False)
            leak_out = os.path.join(self.tmp, f"rescore-leak-{column}")
            with self.on_cpu(), self.assertRaisesRegex(ValueError, "in both"):
                probe.main(dict(cfg, val_only=True, rescore={"out": leak_out, "manifest": leaked_path}))
            self.assertFalse(os.path.lexists(leak_out))
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "absolute path"):
            probe.main(dict(cfg, val_only=True, rescore={"out": os.path.join(self.tmp, "rescore-rel"),
                                                         "manifest": "external.csv"}))
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "rescore.out"):
            probe.main(dict(cfg, val_only=True, rescore={"manifest": external_path}))
        self.assertFalse(os.path.lexists(os.path.join(self.tmp, "rescore-rel")))

    def test_a_run_trained_with_fixed_bags_can_be_rescored_with_random_ones(self):
        cfg = self.config(os.path.join(self.tmp, "fixed-bags"))
        cfg["experiment"]["data"]["shuffle_videos"] = False
        with self.on_cpu():
            probe.main(dict(cfg))
        out = os.path.join(self.tmp, "rescore-fixed-run")
        with self.on_cpu():
            probe.main(dict(cfg, val_only=True, rescore={"out": out, "sampling_mode": "random", "num_bags": 2}))
        with open(os.path.join(out, "val_metrics.json")) as f:
            result = json.load(f)
        self.assertEqual(result["rescore"]["changed"], ["num_bags", "sampling_mode"])
        self.assertEqual(result["val"]["num_bags"], 2)
        self.assertEqual(result["run_info"]["splits"]["train"]["selection"], probe.SELECTION["fixed"])
        self.assertEqual(result["run_info"]["splits"]["val"]["selection"], probe.SELECTION["seeded_random"])

    def test_a_run_trained_with_filler_families_can_be_rescored_without_them(self):
        cfg = self.config(os.path.join(self.tmp, "filler-run"))
        cfg["experiment"]["data"].update(sampling_mode="view_balanced", filler_families=["A2C"])
        with self.on_cpu():
            probe.main(dict(cfg))
        # Random bags need the run's filler families removed; left in, the dataset refuses them.
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "filler_families"):
            probe.main(dict(cfg, val_only=True, rescore={"out": os.path.join(self.tmp, "rescore-filler-x"),
                                                         "sampling_mode": "random"}))
        self.assertFalse(os.path.lexists(os.path.join(self.tmp, "rescore-filler-x")))
        for name, bags, changed, selection in (
                ("random", {"sampling_mode": "random", "filler_families": None}, ["filler_families", "sampling_mode"],
                 probe.SELECTION["seeded_random"]),
                ("view-balanced", {"filler_families": None}, ["filler_families"], probe.SELECTION["view_balanced"])):
            out = os.path.join(self.tmp, f"rescore-filler-{name}")
            with self.on_cpu():
                probe.main(dict(cfg, val_only=True, rescore={"out": out, **bags}))
            with open(os.path.join(out, "val_metrics.json")) as f:
                result = json.load(f)
            self.assertEqual(result["rescore"]["changed"], changed)
            self.assertEqual(result["rescore"]["run_bags"]["filler_families"], ["A2C"])
            self.assertIsNone(result["rescore"]["bags"]["filler_families"])
            self.assertEqual(result["training_fingerprint"]["settings"]["data"]["filler_families"], ["A2C"])
            self.assertEqual(result["run_info"]["splits"]["val"]["selection"], selection)

    def test_mixed_bags_train_and_score_as_random_plus_balanced_bags(self):
        """4 mixed evaluation bags are random bags 0-1 and view-balanced (filler) bags 0-1: the mixed-trained probe's
        own scoring is the average of its two rescores with those bags."""
        cfg = self.config(os.path.join(self.tmp, "mixed"))
        # 2 slots: the 3-video validation study gets other videos in random and in view-balanced bags.
        cfg["experiment"]["data"].update(num_videos=2, sampling_mode="mixed", filler_families=["A2C"], eval_seed=5)
        cfg["experiment"]["evaluation"]["num_bags"] = 4
        cfg["experiment"]["optimization"]["num_epochs"] = 1
        folder = self.folder(cfg)
        with self.on_cpu():
            probe.main(dict(cfg))
            probe.main(dict(cfg, val_only=True))
        tables = {"mixed": pd.read_csv(os.path.join(folder, "val_predictions.csv"))}
        with open(os.path.join(folder, "val_metrics.json")) as f:
            result = json.load(f)
        self.assertEqual(result["training_fingerprint"]["settings"]["data"]["sampling_mode"], "mixed")
        self.assertEqual(result["run_info"]["splits"]["train"]["selection"], probe.SELECTION["mixed"])
        for name, bags, expected in (
                ("random", {"sampling_mode": "random", "filler_families": None, "num_bags": 2},
                 ["filler_families", "num_bags", "sampling_mode"]),
                ("balanced", {"sampling_mode": "view_balanced", "num_bags": 2}, ["num_bags", "sampling_mode"])):
            out = os.path.join(self.tmp, f"mixed-rescore-{name}")
            with self.on_cpu():
                probe.main(dict(cfg, val_only=True, rescore={"out": out, **bags}))
            with open(os.path.join(out, "val_metrics.json")) as f:
                rescored = json.load(f)
            self.assertEqual(rescored["rescore"]["changed"], expected)
            self.assertEqual(rescored["rescore"]["run_bags"]["sampling_mode"], "mixed")
            tables[name] = pd.read_csv(os.path.join(out, "val_predictions.csv"))
        # A mixed rescore of the run with its own settings reproduces its predictions.
        same = os.path.join(self.tmp, "mixed-rescore-same")
        with self.on_cpu():
            probe.main(dict(cfg, val_only=True, rescore={"out": same}))
        pd.testing.assert_frame_equal(pd.read_csv(os.path.join(same, "val_predictions.csv")), tables["mixed"])
        mixed, plain, balanced = tables["mixed"], tables["random"], tables["balanced"]
        for column in ("study_id", "lvef_label", "as_present_label"):
            pd.testing.assert_series_equal(mixed[column], plain[column])
        # The two schemes do give other bags here, so the equality below says which bags the mixed scoring used.
        self.assertGreater(np.abs(plain.lvef_prediction - balanced.lvef_prediction).max(), 1e-4)
        for column in ("lvef_prediction", "as_present_prediction"):
            np.testing.assert_allclose(mixed[column], (plain[column] + balanced[column]) / 2, rtol=1e-5)

    def test_flat_study_rope_trains_resumes_and_is_fingerprinted_only_when_on(self):
        cfg = self.config(os.path.join(self.tmp, "flat-rope"))
        cfg["experiment"]["classifier"].update(num_probe_blocks=2, study_use_rope=True)
        with self.on_cpu():
            with mock.patch.object(probe, "train_one_epoch", side_effect=stop_after(1, probe.train_one_epoch)), \
                    self.assertRaises(Interrupted):
                probe.main(cfg)
            probe.main(cfg)
            probe.main(dict(cfg, val_only=True))
        with open(os.path.join(self.folder(cfg), "val_metrics.json")) as f:
            result = json.load(f)
        self.assertTrue(np.isfinite(result["val"]["score"]))
        classifier = result["training_fingerprint"]["settings"]["classifier"]
        self.assertIs(classifier["study_use_rope"], True)
        self.assertEqual(classifier["token_grid"], [2, 2, 2])
        # A probe trained with study RoPE is neither resumed nor scored without it.
        import copy
        changed = copy.deepcopy(cfg)
        del changed["experiment"]["classifier"]["study_use_rope"]
        with self.on_cpu(), self.assertRaises((ValueError, RuntimeError)):
            probe.main(dict(changed, val_only=True))
        # Off, the option leaves no key, so runs made before it existed keep their fingerprints.
        for classifier in ({"pooling_mode": "attentive"}, {"pooling_mode": "attentive", "study_use_rope": False}):
            options = probe.study_probe_options(classifier, cfg["experiment"]["data"], cfg["model_kwargs"])
            self.assertNotIn("study_use_rope", options)
            self.assertIsNone(options["token_grid"])
