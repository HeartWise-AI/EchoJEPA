"""PanEcho resume must not run code from a checkpoint file in the run directory.

With ``--resume``, ``train.main`` lists every ``.pt`` file in the run directory
and loads the one whose name ends in the largest integer, with
``weights_only=True``. On the PyTorch pinned by ``content/panecho.yml`` that
load hands a TorchScript archive to ``torch.jit.load``, and the archive's
``__setstate__`` runs before any weights are copied into the model.

These tests plant ``chkpt_epoch-999999999.pt`` beside a real lower-numbered
checkpoint and start ``main``. They fail while loading the archive writes a
marker file. They pass once that load refuses the archive and leaves no file
behind. A checkpoint of weights still loads. Replacing the file after the first
read must not run either: a check that opens the path, then loads the path
again, still fails.

``train_echonetdynamic.main`` has the same load for resume and for
``--model_dir_path``, and ``train_echonetpediatric.main`` has it for
``--model_dir_path``. Neither ``main`` reaches that load: the dynamic trainer
passes ``sampling_rate`` into ``EchoNetDynamicDataset`` and raises ``TypeError``,
and the pediatric trainer evaluates ``self.augment`` and raises ``NameError``.
Those calls are not started here.
"""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

import torch
import torch.distributed as dist

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "evals", "video_classification_frozen", "modelcustom", "PanEcho", "src")
TASKS = os.path.join(REPO, "evals", "video_classification_frozen", "modelcustom", "PanEcho", "content", "tasks.json")

_SAVED_PATH = None
_BEFORE_MODULES = None
_SHADOWED = {}
_TRAINER_MODULES = (
    "train",
    "train_echonetdynamic",
    "train_echonetpediatric",
    "dataset",
    "ddp_utils",
    "models",
    "utils",
)
_MODEL_DIR = "3dresnet18_rand_clip-len-16_num-clips-4_lr-0.0001_1ep_patience-1_bs-1_drp-0.0"


def setUpModule():
    global _SAVED_PATH, _BEFORE_MODULES
    _SAVED_PATH = list(sys.path)
    _BEFORE_MODULES = set(sys.modules)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    for name in _TRAINER_MODULES:
        if name in sys.modules:
            _SHADOWED[name] = sys.modules.pop(name)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29541")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1)


def tearDownModule():
    if dist.is_initialized():
        dist.destroy_process_group()
    sys.path[:] = _SAVED_PATH
    for name in _TRAINER_MODULES:
        if name not in _BEFORE_MODULES or name in _SHADOWED:
            sys.modules.pop(name, None)
    sys.modules.update(_SHADOWED)
    _SHADOWED.clear()


def _training_args(data_dir, output_dir, resume=True, model_dir_path=""):
    return argparse.Namespace(
        model_dir_path=model_dir_path,
        model_name="3dresnet18",
        transformer_dropout=0.0,
        arch="",
        pooling="mean",
        rand_init=True,
        normalization="",
        augment=False,
        clip_len=16,
        num_clips=4,
        use_class_weights=False,
        lr=1e-4,
        cos_anneal=False,
        T_0=5,
        eta_min=1e-6,
        max_epochs=1,
        patience=1,
        batch_size=1,
        adamw=False,
        wd=0.0,
        fc_dropout=0.0,
        seed=0,
        amp=False,
        output_dir=output_dir,
        resume=resume,
        data_dir=data_dir,
        reduce_lr=False,
        n_layers=4,
        n_heads=8,
        sampling_rate=1,
    )


def _label_tables(data_dir):
    with open(TASKS, encoding="utf-8") as handle:
        columns = list(json.load(handle))
    header = ",".join(columns)
    row = ",".join(["1"] * len(columns))
    os.makedirs(data_dir, exist_ok=True)
    for name in ("041824_train_labels.csv", "041824_val_labels.csv", "041824_test_labels.csv"):
        with open(os.path.join(data_dir, name), "w", encoding="utf-8") as handle:
            handle.write(header + "\n" + row + "\n")


def _weights(path, value):
    torch.save({"weights": {"bias": torch.tensor([value])}, "optimizer": {}}, path)


def _archive(directory, name, marker):
    """TorchScript archive whose ``__setstate__`` writes ``marker`` while it is loaded."""
    source = os.path.join(directory, "payload.py")
    text = (
        "import torch\n"
        "class Payload(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.x = torch.nn.Parameter(torch.zeros(1))\n"
        "    def forward(self, y):\n"
        "        return y + self.x\n"
        "    @torch.jit.export\n"
        "    def __getstate__(self):\n"
        "        return (self.x,)\n"
        "    @torch.jit.export\n"
        "    def __setstate__(self, state):\n"
        f"        torch.save(torch.zeros(1), {marker!r})\n"
        "        self.x = state[0]\n"
        "        self.training = True\n"
    )
    with open(source, "w", encoding="utf-8") as handle:
        handle.write(text)
    spec = importlib.util.spec_from_file_location("panecho_resume_payload", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = os.path.join(directory, name)
    torch.jit.script(module.Payload()).save(destination)
    if os.path.exists(marker):
        os.remove(marker)
    return destination


def _replace_after_first_read(target, archive):
    """After the first read of ``target``, swap in ``archive``. The open file keeps the old bytes."""
    real_open = open
    seen = {"count": 0}

    def open_and_swap(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        try:
            path = os.path.abspath(os.fspath(file))
        except TypeError:
            return handle
        if path == os.path.abspath(target) and "r" in str(mode):
            seen["count"] += 1
            if seen["count"] == 1 and os.path.exists(archive):
                os.replace(archive, target)
        return handle

    return open_and_swap


class PanEchoResumeCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = os.path.join(self.tmp.name, "out")
        os.mkdir(self.output)
        self.data = os.path.join(self.tmp.name, "data")
        self.marker = os.path.join(self.tmp.name, "ran.pt")
        _label_tables(self.data)

    def _model_dir(self):
        path = os.path.join(self.output, _MODEL_DIR)
        os.makedirs(path, exist_ok=True)
        return path

    def _assert_not_run(self, call):
        try:
            call()
        except FileNotFoundError:
            raise
        except Exception:
            pass
        self.assertFalse(
            os.path.exists(self.marker),
            "loading the checkpoint ran code from the archive",
        )

    def _stop_after_weights(self):
        seen = {}

        def load_state_dict(module, state_dict, *args, **kwargs):
            seen["state"] = state_dict
            raise RuntimeError("stop after weights")

        return seen, load_state_dict

    def test_resume_does_not_run_the_highest_numbered_archive(self):
        import train as panecho_train

        model_dir = self._model_dir()
        _weights(os.path.join(model_dir, "chkpt_epoch-1.pt"), 1.0)
        _archive(self.tmp.name, "payload.pt", self.marker)
        os.replace(
            os.path.join(self.tmp.name, "payload.pt"),
            os.path.join(model_dir, "chkpt_epoch-999999999.pt"),
        )
        self.assertFalse(os.path.exists(self.marker))
        self._assert_not_run(lambda: panecho_train.main(_training_args(self.data, self.output)))

    def test_resume_still_loads_a_weight_checkpoint(self):
        import train as panecho_train

        model_dir = self._model_dir()
        _weights(os.path.join(model_dir, "chkpt_epoch-1.pt"), 4.0)
        seen, spy = self._stop_after_weights()
        with mock.patch("torch.nn.Module.load_state_dict", spy):
            self._assert_not_run(lambda: panecho_train.main(_training_args(self.data, self.output)))
        self.assertEqual(seen["state"]["bias"].tolist(), [4.0])

    def test_resume_does_not_run_an_archive_swapped_in_after_the_first_read(self):
        import torch.serialization as serialization
        import train as panecho_train

        model_dir = self._model_dir()
        target = os.path.join(model_dir, "chkpt_epoch-1.pt")
        _weights(target, 2.0)
        archive = _archive(self.tmp.name, "payload.pt", self.marker)
        open_and_swap = _replace_after_first_read(target, archive)
        seen, spy = self._stop_after_weights()
        with (
            mock.patch("builtins.open", open_and_swap),
            mock.patch.object(serialization, "open", open_and_swap, create=True),
            mock.patch("torch.nn.Module.load_state_dict", spy),
        ):
            self._assert_not_run(lambda: panecho_train.main(_training_args(self.data, self.output)))
        self.assertEqual(seen["state"]["bias"].tolist(), [2.0])


if __name__ == "__main__":
    unittest.main()
