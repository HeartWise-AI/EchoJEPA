# tests/utils/test_panecho_task_array_pickle.py

"""PanEcho training must not run code from the pickled task array.

The main trainer used to load `041824_tasks.npy` from the data directory, and the
EchoNet-Dynamic trainer that array from the sibling of the data directory, each with
`allow_pickle=True`. These tests put a NumPy object array at the path each `main`
read, then start that `main`. They fail while loading the array runs code.

The pediatric trainer read its array from a fixed path outside the repository
(`PEDIATRIC_TASKS`), which a test cannot write without root. Its test starts that
`main` and fails if anything loads a NumPy file with pickling allowed.
"""

import argparse
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "evals", "video_classification_frozen", "modelcustom", "PanEcho", "src")
PEDIATRIC_TASKS = "/mnt/nfs_echo_yale/010624_multiview_preprocessed/041824_tasks.npy"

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


def setUpModule():
    global _SAVED_PATH, _BEFORE_MODULES
    _SAVED_PATH = list(sys.path)
    _BEFORE_MODULES = set(sys.modules)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    # Under `unittest discover -s tests`, the test packages `models` and `utils` are already imported under the
    # trainers' module names; set them aside so the trainers import their own `models.py` and `utils.py`.
    for name in _TRAINER_MODULES:
        if name in sys.modules:
            _SHADOWED[name] = sys.modules.pop(name)


def tearDownModule():
    sys.path[:] = _SAVED_PATH
    for name in _TRAINER_MODULES:
        if name not in _BEFORE_MODULES or name in _SHADOWED:
            sys.modules.pop(name, None)
    sys.modules.update(_SHADOWED)
    _SHADOWED.clear()


def _marker_array(path):
    class Marker:
        def __reduce__(self):
            return (eval, (f"__import__('pathlib').Path({path!r}).write_text('executed')",))

    return np.array([Marker()], dtype=object)


def _write_tasks(path, sentinel):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    previous = None
    if os.path.exists(path):
        with open(path, "rb") as handle:
            previous = handle.read()
    np.save(path, _marker_array(sentinel))
    return previous


def _training_args(data_dir, output_dir):
    return argparse.Namespace(
        model_dir_path="",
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
        resume=False,
        data_dir=data_dir,
        reduce_lr=False,
        n_layers=4,
        n_heads=8,
        sampling_rate=1,
    )


def _assert_object_npy(testcase, path):
    with open(path, "rb") as handle:
        magic = handle.read(6)
        header = handle.read(128)
    testcase.assertEqual(magic, b"\x93NUMPY")
    testcase.assertIn(b"|O", header)


class PanEchoTaskArrayPickleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = os.path.join(self.tmp.name, "out")
        os.mkdir(self.output)
        self.sentinel = os.path.join(self.tmp.name, "executed")

    def _ran(self, call):
        try:
            call()
        except Exception:
            pass
        self.assertFalse(
            os.path.exists(self.sentinel),
            "loading the task array ran code from the object file",
        )

    def test_main_trainer_does_not_run_code_from_the_data_dir_task_array(self):
        import train as panecho_train

        data_dir = os.path.join(self.tmp.name, "data")
        os.mkdir(data_dir)
        for name in ("041824_train_labels.csv", "041824_val_labels.csv", "041824_test_labels.csv"):
            with open(os.path.join(data_dir, name), "w", encoding="utf-8") as handle:
                handle.write("EF\n55\n")
        tasks = os.path.join(data_dir, "041824_tasks.npy")
        _write_tasks(tasks, self.sentinel)
        _assert_object_npy(self, tasks)
        self.assertFalse(os.path.exists(self.sentinel))
        self._ran(lambda: panecho_train.main(_training_args(data_dir, self.output)))

    def test_echonet_dynamic_trainer_does_not_run_code_from_the_sibling_task_array(self):
        import train_echonetdynamic

        data_dir = os.path.join(self.tmp.name, "EchoNet-Dynamic")
        os.mkdir(data_dir)
        with open(os.path.join(data_dir, "FileList.csv"), "w", encoding="utf-8") as handle:
            handle.write("FileName,Split,EF\nabc,train,55\n")
        tasks = os.path.join(data_dir, "..", "010624_multiview_preprocessed", "041824_tasks.npy")
        _write_tasks(tasks, self.sentinel)
        _assert_object_npy(self, tasks)
        self.assertFalse(os.path.exists(self.sentinel))
        self._ran(lambda: train_echonetdynamic.main(_training_args(data_dir, self.output)))

    def test_pediatric_trainer_does_not_run_code_from_the_fixed_task_array(self):
        import train_echonetpediatric

        data_dir = os.path.join(self.tmp.name, "pediatric")
        for view in ("A4C", "PSAX"):
            folder = os.path.join(data_dir, view)
            os.makedirs(folder)
            with open(os.path.join(folder, "FileList.csv"), "w", encoding="utf-8") as handle:
                handle.write("FileName,Split,EF\nabc-1,0,55\n")
        pickled = []
        real_load = np.load

        def load(*args, **kwargs):
            if kwargs.get("allow_pickle"):
                pickled.append(args[0] if args else kwargs.get("file"))
                raise AssertionError("np.load with allow_pickle=True")
            return real_load(*args, **kwargs)

        with mock.patch.object(np, "load", load):
            self._ran(lambda: train_echonetpediatric.main(_training_args(data_dir, self.output)))
        self.assertEqual(pickled, [], "the pediatric trainer loads a NumPy file with pickling allowed")


if __name__ == "__main__":
    unittest.main()
