# tests/utils/test_encoder_checkpoint_deserialization.py

"""Encoder checkpoints named by an evaluation config must not run code when the probe loads them.

PyTorch 2.5 unpickles `torch.load` unless `weights_only=True`. A checkpoint that unpickles to a
callable therefore runs during the load, before the encoder checks the state dict. These tests
fail while that happens and pass once every loader below refuses such a file without running it.
"""

import multiprocessing
import os
import sys
import shutil
import tempfile
import unittest
from unittest import mock

import torch
import yaml

from evals.action_anticipation_frozen.models import init_module as init_action_encoder
from evals.image_classification_frozen.models import init_module as init_image_encoder
from evals.video_classification_frozen.modelcustom import (
    deepcoro_clip_echojepa_encoder,
    echo_prime_encoder,
    videomae_encoder,
    vjepa_2_1_encoder,
)
from evals.video_classification_frozen.models import init_module as init_video_encoder

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Architecture name that is not a constructor. Loaders that unpickle before building the
# network then stop; the load itself is what these tests observe.
MISSING_MODEL = "missing_model"


# Importing the action-anticipation probe, and the probe and training entry points these tests drive, set the
# multiprocessing start method to "spawn" and MASTER_ADDR/MASTER_PORT; the VideoMAE adapter puts a folder with its own
# `src` package on sys.path. Undo all of it so later modules' DataLoader workers and launchers run as before.
multiprocessing.set_start_method(None, force=True)
_SAVED = {}


def setUpModule():
    _SAVED["env"] = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT")}
    _SAVED["path"] = list(sys.path)


def tearDownModule():
    multiprocessing.set_start_method(None, force=True)
    for key, value in _SAVED["env"].items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    sys.path[:] = _SAVED["path"]


def plant(path):
    """Side effect of unpickling: create `path`. Returning nothing is enough for the loader to fail next."""
    with open(path, "w") as handle:
        handle.write("ran")


class RunsOnLoad:
    """A checkpoint value whose unpickling calls `plant`."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return plant, (self.path,)


class TestEncoderCheckpointDoesNotRunCode(unittest.TestCase):

    def setUp(self):
        # The product does not set this. Forcing it would hide a loader that still omits weights_only.
        os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        # A refused load is retried by robust_checkpoint_loader; the wait is not part of the check.
        patcher = mock.patch("src.utils.checkpoint_loader.time.sleep")
        patcher.start()
        self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.marker = os.path.join(tmp.name, "ran")
        self.checkpoint = os.path.join(tmp.name, "checkpoint.pt")
        torch.save(
            {"target_encoder": RunsOnLoad(self.marker), "video_encoder": RunsOnLoad(self.marker)},
            self.checkpoint,
        )

    def assert_refused(self, load):
        error = None
        try:
            load()
        except Exception as exc:
            error = exc
        self.assertFalse(
            os.path.exists(self.marker),
            "loading the checkpoint ran code from it before the loader finished",
        )
        self.assertIsNotNone(error, "the loader accepted a checkpoint that is not a tensor state dict")

    def module_name(self, config_path):
        with open(os.path.join(ROOT, config_path)) as handle:
            params = yaml.safe_load(handle)
        return params["model_kwargs"]["module_name"]

    def load_video_encoder(self, module_name, encoder=None, wrapper=None):
        init_video_encoder(
            module_name=module_name,
            device=torch.device("cpu"),
            frames_per_clip=4,
            resolution=32,
            checkpoint=self.checkpoint,
            model_kwargs={"encoder": encoder or {
                "checkpoint_key": "target_encoder",
                "model_name": MISSING_MODEL,
                "patch_size": 16,
                "tubelet_size": 2,
            }},
            wrapper_kwargs=wrapper or {"max_frames": 8, "use_pos_embed": False},
        )

    def test_lvef_config_checkpoint_does_not_run_code(self):
        module_name = self.module_name("configs/eval/vitg-384/lvef/echojepa_lvef.yaml")
        self.assertEqual(module_name, "evals.video_classification_frozen.modelcustom.vit_encoder_multiclip")
        self.assert_refused(lambda: self.load_video_encoder(module_name))

    def test_view_classification_config_checkpoint_does_not_run_code(self):
        module_name = self.module_name("configs/eval/vitg-384/view/echojepa_view_classification.yaml")
        self.assertEqual(module_name, "evals.video_classification_frozen.modelcustom.vit_encoder_multiclip")
        self.assert_refused(lambda: self.load_video_encoder(module_name))

    def test_multiclip_multilevel_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: self.load_video_encoder(
            "evals.video_classification_frozen.modelcustom.vit_encoder_multiclip_multilevel"))

    def test_multiview_multiclip_checkpoint_does_not_run_code(self):
        module_name = self.module_name("configs/eval/vitg-384/rvsp/echojepa_224px.yaml")
        self.assertEqual(module_name, "evals.video_classification_frozen_multi.modelcustom.vit_encoder_multiclip")
        self.assert_refused(lambda: self.load_video_encoder(module_name))

    def test_multiview_multilevel_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: self.load_video_encoder(
            "evals.video_classification_frozen_multi.modelcustom.vit_encoder_multiclip_multilevel"))

    def test_study_config_checkpoint_does_not_run_code(self):
        module_name = self.module_name("configs/eval/vitl/study_multitask_frozen.yaml")
        self.assertEqual(module_name, "evals.video_classification_frozen.modelcustom.vit_encoder_multiclip")
        self.assert_refused(lambda: self.load_video_encoder(module_name))

    def test_vjepa_2_1_encoder_checkpoint_does_not_run_code(self):
        # This adapter builds the network, then reads the checkpoint, so the model has to construct.
        self.assert_refused(lambda: vjepa_2_1_encoder.init_module(
            resolution=32,
            frames_per_clip=4,
            checkpoint=self.checkpoint,
            model_kwargs={"encoder": {"model_name": "vit_tiny", "checkpoint_key": "target_encoder"}},
            wrapper_kwargs={},
        ))

    def test_deepcoro_encoder_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: deepcoro_clip_echojepa_encoder.init_module(
            resolution=32,
            frames_per_clip=4,
            checkpoint=self.checkpoint,
            model_kwargs={"encoder": {"model_name": "vit_tiny"}},
            wrapper_kwargs={},
        ))

    def test_echo_prime_encoder_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: echo_prime_encoder.init_module(
            resolution=224,
            frames_per_clip=16,
            checkpoint=self.checkpoint,
            model_kwargs={},
            wrapper_kwargs={},
        ))

    def test_videomae_encoder_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: videomae_encoder.init_module(
            resolution=224,
            frames_per_clip=16,
            checkpoint=self.checkpoint,
            model_kwargs={"encoder": {"model_name": "vit_small_patch16_224", "tubelet_size": 2}},
            wrapper_kwargs={},
        ))

    def test_image_encoder_checkpoint_does_not_run_code(self):
        module_name = self.module_name("configs/eval/vitg-384/vjepa2/in1k.yaml")
        self.assertEqual(module_name, "evals.image_classification_frozen.modelcustom.vit_encoder")
        self.assert_refused(lambda: init_image_encoder(
            module_name=module_name,
            device=torch.device("cpu"),
            resolution=32,
            checkpoint=self.checkpoint,
            model_kwargs={"encoder": {
                "checkpoint_key": "target_encoder",
                "model_name": MISSING_MODEL,
                "patch_size": 16,
            }},
            wrapper_kwargs={"img_as_video_nframes": 2},
        ))

    def test_action_anticipation_encoder_checkpoint_does_not_run_code(self):
        module_name = self.module_name("configs/eval/vitg-384/vjepa2/ek100.yaml")
        self.assertEqual(
            module_name,
            "evals.action_anticipation_frozen.modelcustom.vit_encoder_predictor_concat_ar",
        )
        self.assert_refused(lambda: init_action_encoder(
            module_name=module_name,
            device=torch.device("cpu"),
            frames_per_clip=4,
            frames_per_second=4,
            resolution=32,
            checkpoint=self.checkpoint,
            model_kwargs={
                "encoder": {
                    "checkpoint_key": "target_encoder",
                    "model_name": MISSING_MODEL,
                    "patch_size": 16,
                    "tubelet_size": 2,
                },
                "predictor": {"model_name": MISSING_MODEL},
            },
            wrapper_kwargs={},
        ))

    def _video_eval(self):
        # Importing the probe sets the process temp directory; put it back so other tests are unaffected.
        previous_temp = tempfile.tempdir
        previous_tmpdir = os.environ.get("TMPDIR")
        from evals.video_classification_frozen import eval as probe

        tempfile.tempdir = previous_temp
        if previous_tmpdir is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = previous_tmpdir
        return probe

    def _action_eval(self):
        from evals.action_anticipation_frozen import eval as probe
        return probe

    def _image_eval(self):
        from evals.image_classification_frozen import eval as probe
        return probe

    def _place(self, name):
        folder = os.path.join(os.path.dirname(self.checkpoint), "probe")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, name)
        shutil.copy(self.checkpoint, path)
        return folder, path

    def test_probe_resume_checkpoint_does_not_run_code(self):
        probe = self._video_eval()
        self.assert_refused(lambda: probe.load_checkpoint(
            torch.device("cpu"), self.checkpoint, [], [], None))

    def test_probe_finished_check_does_not_run_code(self):
        probe = self._video_eval()
        folder, _ = self._place("latest.pt")
        self.assert_refused(lambda: probe.check_finished(folder, 1))

    def test_probe_best_restore_does_not_run_code(self):
        probe = self._video_eval()
        folder, _ = self._place("best.pt")
        self.assert_refused(lambda: probe.restore_best(folder, 1))

    def test_probe_checkpoint_reference_does_not_run_code(self):
        probe = self._video_eval()
        self.assert_refused(lambda: probe.checkpoint_reference(
            self.checkpoint, "classification", ["head"], None))

    def test_probe_test_load_does_not_run_code(self):
        probe = self._video_eval()
        self.assert_refused(lambda: probe.run_test(
            torch.device("cpu"), None, [None], None, 1, 0, self.checkpoint, "classification",
            False, 0.0, 1.0, ["head"], os.path.dirname(self.checkpoint), 0, 1))

    def test_probe_load_pretrained_does_not_run_code(self):
        probe = self._video_eval()
        self.assert_refused(lambda: probe.load_pretrained(None, self.checkpoint))

    def test_multiview_selected_head_does_not_run_code(self):
        self._video_eval()  # the multi-view probe imports it and would replace the process temp directory
        from evals.video_classification_frozen_multi import eval as multi
        self.assert_refused(lambda: multi.load_selected_head(self.checkpoint, [None], None))

    def test_image_probe_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: self._image_eval().load_checkpoint(
            torch.device("cpu"), self.checkpoint, [], [], None))

    def test_action_probe_checkpoint_does_not_run_code(self):
        self.assert_refused(lambda: self._action_eval().load_checkpoint(
            torch.device("cpu"), self.checkpoint, [], [], None))
