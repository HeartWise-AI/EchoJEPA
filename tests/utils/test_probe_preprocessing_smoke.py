# tests/utils/test_probe_preprocessing_smoke.py

"""`temporal_padding` and `square` through the frozen EF probe and the study probe, end to end on CPU (the fixtures of
tests/utils/test_probe_smoke.py and test_study_probe_smoke.py): a probe on the defaults keeps the fingerprint it had
before the options existed, a probe trained with them records them, and resuming, `test_only`, `val_only`, a rescore
and an external manifest refuse a config that reads clips otherwise than the probe was trained."""

import copy
import json
import os
import unittest

import numpy as np
import pandas as pd
import torch

from evals.study_multitask_frozen import eval as study_probe
from evals.video_classification_frozen import eval as ef_probe
from tests.utils import test_probe_smoke as ef_smoke
from tests.utils import test_study_probe_smoke as study_smoke

RETRAIN = {"temporal_padding": "cycle", "square": "resize"}


def fixture_of(base):
    """`base` with its fixture (`setUpClass`) and helpers but none of its own tests, which run in their module."""
    return type(f"{base.__name__}Fixture", (base,), {n: None for n in dir(base) if n.startswith("test_")})


_EfFixture = fixture_of(ef_smoke.TestProbeSmoke)
_StudyFixture = fixture_of(study_smoke.TestStudyProbeSmoke)


def with_data(cfg, **data):
    cfg = copy.deepcopy(cfg)
    cfg["experiment"]["data"].update(data)
    for key in [k for k, v in data.items() if v is None]:
        del cfg["experiment"]["data"][key]
    return cfg


class TestEfProbePreprocessing(_EfFixture):

    def run_config(self, name, **data):
        cfg = with_data(self.config(os.path.join(self.tmp, name)), **data)
        cfg["experiment"]["optimization"]["num_epochs"] = 1
        return cfg, os.path.join(cfg["folder"], "video_classification_frozen", cfg["tag"])

    def test_defaults_keep_the_fingerprint_and_other_settings_are_refused(self):
        cfg, folder = self.run_config("defaults")
        with self.on_cpu():
            ef_probe.main(copy.deepcopy(cfg))
        best = torch.load(os.path.join(folder, "best.pt"), map_location="cpu", weights_only=False)
        for key in RETRAIN:
            self.assertNotIn(key, best["fingerprint"]["settings"]["clips"])
        with open(os.path.join(folder, "run_info.json")) as f:
            self.assertEqual(json.load(f)["preprocessing"], {"temporal_padding": "black", "square": None})
        for data in ({"temporal_padding": "cycle"}, {"square": "pad"}):
            for mode in ("test_only", "val_only"):
                with self.subTest(data=data, mode=mode), self.on_cpu(), \
                        self.assertRaisesRegex(ValueError, "clip preprocessing"):
                    ef_probe.main(dict(with_data(cfg, **data), **{mode: True}))
        self.assertFalse(os.path.exists(os.path.join(folder, "test_metrics.json")))
        with self.on_cpu():  # explicit defaults are the defaults
            ef_probe.main(dict(with_data(cfg, temporal_padding="black", square=None), test_only=True))
        self.assertTrue(os.path.exists(os.path.join(folder, "test_metrics.json")))

    def test_a_probe_trained_with_the_options_records_them_and_is_scored_only_with_them(self):
        cfg, folder = self.run_config("retrain", **RETRAIN)
        with self.on_cpu():
            ef_probe.main(copy.deepcopy(cfg))
        best = torch.load(os.path.join(folder, "best.pt"), map_location="cpu", weights_only=False)
        self.assertEqual({k: best["fingerprint"]["settings"]["clips"][k] for k in RETRAIN}, RETRAIN)
        with open(os.path.join(folder, "run_info.json")) as f:
            self.assertEqual(json.load(f)["preprocessing"], RETRAIN)
        default = with_data(cfg, temporal_padding=None, square=None)
        for mode in ("test_only", "val_only"):
            with self.subTest(mode=mode), self.on_cpu(), self.assertRaisesRegex(ValueError, "clip preprocessing"):
                ef_probe.main(dict(default, **{mode: True}))
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "settings.clips"):  # resume
            ef_probe.main(copy.deepcopy(default))
        with self.on_cpu():
            ef_probe.main(dict(cfg, test_only=True))
        with open(os.path.join(folder, "test_metrics.json")) as f:
            self.assertEqual(json.load(f)["run_info"]["preprocessing"], RETRAIN)


class TestStudyProbePreprocessing(_StudyFixture):

    def run_config(self, name, **data):
        cfg = with_data(self.config(os.path.join(self.tmp, name)), **data)
        cfg["experiment"]["optimization"]["num_epochs"] = 1
        return cfg

    def external_manifest(self):
        manifest = pd.read_csv(self.manifest, dtype=str)
        external = manifest[manifest.split == "val"].drop(columns="split").copy()
        external["study_id"], external["patient_id"] = "ext-" + external.study_id, "ext-" + external.patient_id
        path = os.path.join(self.tmp, "external-preprocessing.csv")
        external.to_csv(path, index=False)
        return path

    def test_defaults_keep_the_fingerprint(self):
        cfg = self.run_config("study-defaults")
        with self.on_cpu():
            study_probe.main(copy.deepcopy(cfg))
        best = torch.load(os.path.join(self.folder(cfg), "best.pt"), map_location="cpu", weights_only=False)
        for key in RETRAIN:
            self.assertNotIn(key, best["fingerprint"]["settings"]["data"])
        with open(os.path.join(self.folder(cfg), "run_info.json")) as f:
            self.assertEqual(json.load(f)["preprocessing"], {"temporal_padding": "black", "square": None})
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "clip preprocessing"):
            study_probe.main(dict(with_data(cfg, square="pad"), val_only=True))

    def test_every_scoring_path_uses_the_probes_preprocessing(self):
        cfg = self.run_config("study-retrain", **RETRAIN)
        with self.on_cpu():
            study_probe.main(copy.deepcopy(cfg))
        folder = self.folder(cfg)
        best = torch.load(os.path.join(folder, "best.pt"), map_location="cpu", weights_only=False)
        self.assertEqual({k: best["fingerprint"]["settings"]["data"][k] for k in RETRAIN}, RETRAIN)

        default = with_data(cfg, temporal_padding=None, square=None)
        external = self.external_manifest()
        out = os.path.join(self.tmp, "rescore-preprocessing")
        for name, run in (("test", dict(default, test_only=True)), ("val", dict(default, val_only=True)),
                          ("rescore", dict(default, val_only=True, rescore={"out": out, "num_bags": 2})),
                          ("external", dict(default, val_only=True, rescore={"out": out, "manifest": external})),
                          ("other square", dict(with_data(cfg, square="pad"), test_only=True))):
            with self.subTest(name), self.on_cpu(), self.assertRaisesRegex(ValueError, "clip preprocessing"):
                study_probe.main(copy.deepcopy(run))
        self.assertFalse(os.path.lexists(out))
        with self.on_cpu(), self.assertRaisesRegex(ValueError, "settings.data"):  # resume
            study_probe.main(copy.deepcopy(default))

        with self.on_cpu():
            study_probe.main(dict(copy.deepcopy(cfg), val_only=True, rescore={"out": out, "manifest": external}))
            study_probe.main(dict(copy.deepcopy(cfg), test_only=True))
        with open(os.path.join(out, "external_metrics.json")) as f:
            result = json.load(f)
        self.assertEqual({k: result["training_fingerprint"]["settings"]["data"][k] for k in RETRAIN}, RETRAIN)
        with open(os.path.join(folder, "test_metrics.json")) as f:
            self.assertEqual(json.load(f)["run_info"]["preprocessing"], RETRAIN)

    def test_region_pooling_frames_are_squared_first(self):
        clip = np.random.default_rng(0).integers(0, 255, (4, 24, 40, 3), dtype=np.uint8)
        plain = study_probe.WholeFrames(16)(clip)[0]
        self.assertTrue(torch.equal(plain, study_probe.WholeFrames(16, square=None)(clip)[0]))
        padded = study_probe.WholeFrames(16, square="pad")(clip)[0]
        self.assertEqual(padded.shape, plain.shape)
        self.assertFalse(torch.equal(padded, plain))
        self.assertEqual(float(padded[:, :, 0].abs().max()), 0.0)  # the top band is black


if __name__ == "__main__":
    unittest.main()
