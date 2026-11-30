# tests/utils/test_image_probe_resume.py

"""The ImageNet frozen probe must resume from ``latest.pt`` without running code stored in it.

These tests fail while ``load_checkpoint`` reads that file through ``robust_checkpoint_loader``
without ``weights_only=True``. A checkpoint whose pickle runs on load has to be refused, and the
refusal has to happen before that pickle runs or changes the file.
"""

import contextlib
import os
import pickle
import tempfile
import unittest
from argparse import Namespace
from unittest import mock

import torch
import yaml

from evals.image_classification_frozen import eval as probe
from evals.main import process_main

CONFIG = "configs/eval/vitg-384/vjepa2/in1k.yaml"
RAN = []
MARKER = []


def mark_ran():
    """Side effect of unpickling a planted ``latest.pt``. A refused load never calls this."""
    RAN.append(True)
    with open(MARKER[0], "w", encoding="utf-8") as handle:
        handle.write("ran")
    return None


class RunsOnLoad:
    """Pickle payload. Unpickling it calls ``mark_ran`` when ``torch.load`` allows arbitrary globals."""

    def __reduce__(self):
        return mark_ran, ()


class TinyClassifier(torch.nn.Module):
    def __init__(self, embed_dim, num_heads, depth, num_classes, use_activation_checkpointing):
        super().__init__()
        self.lin = torch.nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        return self.lin(x)


def fake_encoder(*args, **kwargs):
    module = torch.nn.Linear(1, 1)
    module.embed_dim = 32
    return module


def fake_loader(*args, **kwargs):
    class _Loader:
        def __len__(self):
            return 1

        def __iter__(self):
            return iter(())

    class _Sampler:
        def set_epoch(self, epoch):
            return None

    return _Loader(), _Sampler()


def no_ddp(module, static_graph=True):
    return module


class TestImageProbeResume(unittest.TestCase):

    def setUp(self):
        os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.marker = os.path.join(self.tmp, "payload-ran")
        MARKER[:] = [self.marker]
        RAN.clear()
        with open(CONFIG, encoding="utf-8") as handle:
            self.cfg = yaml.safe_load(handle)
        self.tag = self.cfg["tag"]
        self.folder = os.path.join(self.tmp, "run")
        self.latest = os.path.join(self.folder, "image_classification_frozen", self.tag, "latest.pt")
        os.makedirs(os.path.dirname(self.latest))

    def plant(self, payload):
        torch.save(payload, self.latest)
        with open(self.latest, "rb") as handle:
            return handle.read()

    def enter_resume_stubs(self, stack):
        stack.enter_context(mock.patch.object(probe, "init_module", fake_encoder))
        stack.enter_context(mock.patch.object(probe, "AttentiveClassifier", TinyClassifier))
        stack.enter_context(mock.patch.object(probe, "DistributedDataParallel", no_ddp))
        stack.enter_context(mock.patch.object(probe, "make_dataloader", fake_loader))
        stack.enter_context(mock.patch("evals.main.pprint.PrettyPrinter.pprint", lambda self, *a, **k: None))

    def test_committed_imagenet_config_does_not_run_latest_pt(self):
        """``evals.main`` with the committed ImageNet config resumes ``latest.pt`` and must not run it."""
        self.assertTrue(self.cfg["resume_checkpoint"])
        self.assertEqual(self.cfg["eval_name"], "image_classification_frozen")
        args = Namespace(
            val_only=False,
            test_only=False,
            fname=CONFIG,
            devices=["cuda:0"],
            debugmode=True,
            folder=self.folder,
            override_config_folder=True,
            checkpoint=None,
            model_name=None,
            batch_size=None,
            use_fsdp=False,
        )
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")

        def launch():
            process_main(args, rank=0, fname=CONFIG, world_size=1, devices=args.devices)

        self.addCleanup(self._restore_visible_devices, previous)
        self.assert_refused(launch)

    def test_resume_preempt_does_not_run_latest_pt(self):
        cfg = dict(self.cfg)
        cfg["folder"] = self.folder
        cfg["resume_checkpoint"] = False
        self.assert_refused(lambda: probe.main(cfg, resume_preempt=True))

    def test_load_checkpoint_does_not_run_pickled_code(self):
        def load():
            probe.load_checkpoint(
                device=torch.device("cpu"),
                r_path=self.latest,
                classifiers=[],
                opt=[],
                scaler=None,
                val_only=True,
            )

        self.assert_refused(load)

    def assert_refused(self, call):
        before = self.plant({"payload": RunsOnLoad()})
        refused = False
        with mock.patch("src.utils.checkpoint_loader.time.sleep"):
            with contextlib.ExitStack() as stack:
                self.enter_resume_stubs(stack)
                try:
                    call()
                except pickle.UnpicklingError:
                    refused = True
                except Exception:
                    refused = False
        self.assertEqual(RAN, [])
        self.assertFalse(os.path.exists(self.marker))
        with open(self.latest, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertTrue(refused)

    def test_load_checkpoint_still_reads_a_tensor_checkpoint(self):
        classifier = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(classifier.parameters())
        with torch.no_grad():
            classifier.weight.fill_(1)
        torch.save(
            {
                "classifiers": [classifier.state_dict()],
                "opt": [optimizer.state_dict()],
                "scaler": None,
                "epoch": 4,
            },
            self.latest,
        )
        with torch.no_grad():
            classifier.weight.zero_()
        loaded, _, _, epoch = probe.load_checkpoint(
            device=torch.device("cpu"),
            r_path=self.latest,
            classifiers=[classifier],
            opt=[optimizer],
            scaler=None,
            val_only=False,
        )
        self.assertEqual(epoch, 4)
        self.assertTrue(torch.equal(loaded[0].weight, torch.ones_like(loaded[0].weight)))

    @staticmethod
    def _restore_visible_devices(previous):
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
