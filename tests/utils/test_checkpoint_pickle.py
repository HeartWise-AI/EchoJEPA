"""A replaced pretraining checkpoint must not run code when training resumes.

The echo pretrain config turns resume on and reads `latest.pt` from its checkpoint
folder. These tests plant a pickle payload there and follow the loaders that read it.
They fail while that load executes the payload.
"""

import copy
import multiprocessing
import os
import sys
import pickle
import tempfile
import unittest
from contextlib import ExitStack
from unittest import mock

import torch
import yaml

from app.vjepa import train as vjepa_train
from app.vjepa import utils as vjepa_utils
from app.vjepa_2_1 import check_checkpoint
from app.vjepa_2_1 import utils as vjepa_2_1_utils
from app.vjepa_droid import utils as droid_utils
from evals.action_anticipation_frozen import eval as action_eval
from evals.action_anticipation_frozen.modelcustom import vit_encoder_predictor_concat_ar
from evals.image_classification_frozen import eval as image_eval
from evals.image_classification_frozen.modelcustom import vit_encoder as image_encoder
from evals.video_classification_frozen import eval as video_eval
from evals.video_classification_frozen.modelcustom import deepcoro_clip_echojepa_encoder
from evals.video_classification_frozen.modelcustom import echo_prime_encoder
from evals.video_classification_frozen.modelcustom import vit_encoder_multiclip
from evals.video_classification_frozen.modelcustom import vit_encoder_multiclip_multilevel
from evals.video_classification_frozen.modelcustom import vjepa_2_1_encoder
from evals.video_classification_frozen_multi import eval as multi_eval
from evals.video_classification_frozen_multi.modelcustom import vit_encoder_multiclip as multi_encoder
from evals.video_classification_frozen_multi.modelcustom import (
    vit_encoder_multiclip_multilevel as multi_encoder_multilevel,
)
from src.utils.checkpoint_loader import robust_checkpoint_loader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAN = []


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


def mark_ran():
    RAN.append(True)
    raise RuntimeError("checkpoint code ran")


class RunsOnLoad:
    def __reduce__(self):
        return (mark_ran, ())


def plant(directory, name="latest.pt"):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    torch.save({"payload": RunsOnLoad()}, path)
    return path


def load_train_config(name):
    path = os.path.join(ROOT, "configs", "train", "vitg16", name)
    with open(path, "r") as handle:
        return yaml.load(handle, Loader=yaml.FullLoader)


class CheckpointPickleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def refuse(self, load):
        RAN.clear()
        with mock.patch("src.utils.checkpoint_loader.time.sleep"):
            try:
                load()
            except pickle.UnpicklingError:
                caught = "unpickle"
            except Exception:
                caught = "other"
            else:
                caught = "returned"
        self.assertEqual(RAN, [])
        self.assertEqual(caught, "unpickle")

    def test_shared_loader_refuses_a_payload(self):
        path = plant(self.tmp.name)
        self.refuse(lambda: robust_checkpoint_loader(path, map_location=torch.device("cpu")))

    def test_a_tensor_checkpoint_still_loads(self):
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        opt.step()
        path = os.path.join(self.tmp.name, "latest.pt")
        torch.save(
            {
                "encoder": model.state_dict(),
                "predictor": model.state_dict(),
                "target_encoder": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": None,
                "epoch": 4,
                "itr": 0,
            },
            path,
        )
        loaded = robust_checkpoint_loader(path, map_location=torch.device("cpu"), max_retries=1)
        self.assertEqual(loaded["epoch"], 4)
        fresh = torch.nn.Linear(2, 2)
        resumed = vjepa_utils.load_checkpoint(
            path, fresh, torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), opt, None
        )
        self.assertEqual(resumed[5], 4)
        self.assertTrue(torch.equal(resumed[0].weight, model.weight))

    def echo_config(self, name):
        cfg = copy.deepcopy(load_train_config(name))
        cfg["folder"] = self.tmp.name
        return cfg

    def run_pretrain(self, cfg, resume_preempt=False):
        class _Loader:
            def __len__(self):
                return 1

        encoder = torch.nn.Linear(2, 2)
        patches = (
            mock.patch("src.utils.checkpoint_loader.time.sleep"),
            mock.patch("torch.cuda.set_device"),
            mock.patch("app.vjepa.train.init_video_model", return_value=(encoder, torch.nn.Linear(2, 2))),
            mock.patch("app.vjepa.train.init_data", return_value=(_Loader(), mock.Mock())),
            mock.patch("app.vjepa.train.init_opt", return_value=(mock.Mock(), None, mock.Mock(), mock.Mock())),
            mock.patch("app.vjepa.train.MaskCollator"),
            mock.patch("app.vjepa.train.make_transforms"),
        )
        with ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            vjepa_train.main(cfg, resume_preempt=resume_preempt)

    def test_published_echo_pretrain_resume_runs_replaced_latest(self):
        cfg = self.echo_config("pretrain-echo-336px-16f.yaml")
        self.assertTrue(cfg["meta"]["load_checkpoint"])
        self.assertFalse(cfg["optimization"]["force_load_pretrain"])
        self.assertIsNone(cfg["meta"]["read_checkpoint"])
        plant(self.tmp.name, "latest.pt")
        self.refuse(lambda: self.run_pretrain(cfg))

    def test_resume_reads_the_named_file_in_the_checkpoint_folder(self):
        cfg = self.echo_config("pretrain-echo-336px-16f.yaml")
        cfg["meta"]["read_checkpoint"] = "other.pt"
        plant(self.tmp.name, "other.pt")
        self.refuse(lambda: self.run_pretrain(cfg))

    def test_preemption_resumes_latest_even_when_load_checkpoint_is_off(self):
        cfg = self.echo_config("pretrain-echo-336px-16f.yaml")
        cfg["meta"]["load_checkpoint"] = False
        plant(self.tmp.name, "latest.pt")
        self.refuse(lambda: self.run_pretrain(cfg, resume_preempt=True))

    def test_published_echo_cooldown_force_load_runs_replaced_anneal_checkpoint(self):
        cfg = self.echo_config("cooldown-echo-336px-16f.yaml")
        self.assertTrue(cfg["optimization"]["force_load_pretrain"])
        anneal = plant(self.tmp.name, "anneal.pt")
        cfg["optimization"]["anneal_ckpt"] = anneal
        self.refuse(lambda: self.run_pretrain(cfg))

    def test_vjepa_resume_helpers_refuse_a_payload(self):
        path = plant(self.tmp.name)
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        calls = {
            "vjepa.load_checkpoint": lambda: vjepa_utils.load_checkpoint(path, model, model, model, opt, None),
            "vjepa_2_1.load_checkpoint": lambda: vjepa_2_1_utils.load_checkpoint(path, model, model, model, opt, None),
            "load_pretrained_weights": lambda: vjepa_2_1_utils.load_pretrained_weights(path, model, model, model),
            "load_frozen_anchor": lambda: vjepa_2_1_utils.load_frozen_anchor(path, model),
            "droid.load_checkpoint": lambda: droid_utils.load_checkpoint(path, model, model, model, opt, None),
            "droid.load_pretrained": lambda: droid_utils.load_pretrained(
                path, encoder=model, predictor=model, target_encoder=model
            ),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                self.refuse(call)

    def test_probe_loaders_that_share_the_loader_refuse_a_payload(self):
        path = plant(self.tmp.name)
        calls = {
            "video.load_checkpoint": lambda: video_eval.load_checkpoint(torch.device("cpu"), path, [], [], None),
            "video.load_pretrained": lambda: video_eval.load_pretrained(None, path),
            "action.load_checkpoint": lambda: action_eval.load_checkpoint(torch.device("cpu"), path, [], [], None),
            "image.load_checkpoint": lambda: image_eval.load_checkpoint(torch.device("cpu"), path, [], [], None),
            "multi.load_selected_head": lambda: multi_eval.load_selected_head(path, [], None),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                self.refuse(call)

    def test_checkpoint_check_refuses_a_payload_when_the_hash_matches(self):
        path = plant(self.tmp.name, "checked.pt")
        cfg = {
            "model": {
                "model_name": "vit_tiny",
                "pred_depth": 4,
                "pred_embed_dim": 96,
                "pred_num_heads": 3,
                "use_rope": True,
                "use_mask_tokens": True,
                "n_output_distillation": 1,
            },
            "data": {"dataset_fpcs": [4], "patch_size": 16, "tubelet_size": 2, "crop_size": 32},
            "loss": {"predict_all": True},
            "meta": {"use_sdpa": False},
            "mask": [{}],
        }
        digest = check_checkpoint.sha256sum(path)
        calls = {
            "no hash": lambda: check_checkpoint.check(cfg, path, expected_sha256=None),
            "matching hash": lambda: check_checkpoint.check(cfg, path, expected_sha256=digest),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                self.refuse(call)

    def test_probe_checkpoint_reads_that_force_pickle_refuse_a_payload(self):
        folder = self.tmp.name
        latest = plant(folder, "latest.pt")
        best = plant(folder, "best.pt")
        calls = {
            "check_finished": lambda: video_eval.check_finished(folder, 1),
            "restore_best": lambda: video_eval.restore_best(folder, 1),
            "checkpoint_reference_latest": lambda: video_eval.checkpoint_reference(
                latest, "regression", ["lvef"], None
            ),
            "checkpoint_reference_best": lambda: video_eval.checkpoint_reference(best, "regression", ["lvef"], None),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                self.refuse(call)

    def test_encoder_adapters_refuse_a_payload(self):
        path = plant(self.tmp.name, "encoder.pt")
        tiny = {"encoder": {"model_name": "vit_tiny", "patch_size": 16, "tubelet_size": 2}}
        calls = {
            "vit_encoder_multiclip": lambda: vit_encoder_multiclip.init_module(16, 2, path, {}, {}),
            "vit_encoder_multiclip_multilevel": lambda: vit_encoder_multiclip_multilevel.init_module(
                16, 2, path, {}, {}
            ),
            "multi.vit_encoder_multiclip": lambda: multi_encoder.init_module(16, 2, path, {}, {}),
            "multi.vit_encoder_multilevel": lambda: multi_encoder_multilevel.init_module(16, 2, path, {}, {}),
            "image.vit_encoder": lambda: image_encoder.init_module(16, path, {}, {}),
            "action.vit_encoder": lambda: vit_encoder_predictor_concat_ar.init_module(2, 8, 16, path, {}, {}),
            "echo_prime": lambda: echo_prime_encoder.init_module(224, 16, path, {}, {}),
            "vjepa_2_1_encoder": lambda: vjepa_2_1_encoder.init_module(32, 4, path, tiny, {}),
            "deepcoro_encoder": lambda: deepcoro_clip_echojepa_encoder.init_module(32, 4, path, tiny, {}),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                self.refuse(call)


if __name__ == "__main__":
    unittest.main()
