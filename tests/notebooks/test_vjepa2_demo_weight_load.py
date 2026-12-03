"""The V-JEPA demo must load encoder and classifier weights without running code in the file.

The notebook and `notebooks/vjepa2_demo.py` each call `torch.load(..., weights_only=True)` on the
path a researcher downloads. These tests pass a TorchScript archive whose `__setstate__` writes a
marker while it is loaded. They fail while that write happens. They pass once the load refuses the
archive and leaves no file behind. A tensor checkpoint still loads. Replacing the path after the
first open must not change which bytes are loaded.
"""

import ast
import builtins
import json
import os
import shutil
import tempfile
import unittest
import warnings

import torch

from notebooks.vjepa2_demo import (
    load_pretrained_vjepa_classifier_weights,
    load_pretrained_vjepa_pt_weights,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class ArchiveWithSetState(torch.nn.Module):
    def __init__(self, marker: str):
        super().__init__()
        self.marker = marker
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x

    @torch.jit.export
    def __getstate__(self):
        return (self.marker, self.weight)

    @torch.jit.export
    def __setstate__(self, state):
        self.marker = state[0]
        self.weight = state[1]
        torch.save(torch.zeros(1), self.marker)


def notebook_weight_loaders():
    path = os.path.join(ROOT, "notebooks", "vjepa2_demo.ipynb")
    notebook = json.loads(open(path, encoding="utf-8").read())
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if "def load_pretrained_vjepa_pt_weights" not in source:
            continue
        tree = ast.parse(source)
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name
            in {
                "load_pretrained_vjepa_pt_weights",
                "load_pretrained_vjepa_classifier_weights",
            }
        ]
        namespace = {"torch": torch}
        exec(compile(ast.Module(functions, type_ignores=[]), path, "exec"), namespace)
        return (
            namespace["load_pretrained_vjepa_pt_weights"],
            namespace["load_pretrained_vjepa_classifier_weights"],
        )
    raise AssertionError("notebook weight loaders were not found")


class TestVjepa2DemoWeightLoad(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.marker = os.path.join(self.root, "ran.pt")
        self.path = os.path.join(self.root, "weights.pt")
        self.payload = os.path.join(self.root, "payload.pt")
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)
        scripted = torch.jit.script(ArchiveWithSetState(self.marker))
        scripted.save(self.payload)
        if os.path.exists(self.marker):
            os.remove(self.marker)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def assert_refused(self, call):
        try:
            call()
        except Exception:
            refused = True
        else:
            refused = False
        self.assertFalse(os.path.exists(self.marker), "loading the weights ran code from the file")
        self.assertTrue(refused, "a TorchScript archive was accepted as weights")

    def save_archive(self, path):
        if os.path.exists(self.marker):
            os.remove(self.marker)
        shutil.copy(self.payload, path)
        self.assertFalse(os.path.exists(self.marker))

    def test_encoder_archive_runs_on_load(self):
        self.save_archive(self.path)
        model = torch.nn.Linear(2, 2)
        self.assert_refused(lambda: load_pretrained_vjepa_pt_weights(model, self.path))

    def test_classifier_archive_runs_on_load(self):
        self.save_archive(self.path)
        model = torch.nn.Linear(2, 2)
        self.assert_refused(lambda: load_pretrained_vjepa_classifier_weights(model, self.path))

    def test_notebook_encoder_archive_runs_on_load(self):
        load_encoder, _load_classifier = notebook_weight_loaders()
        self.save_archive(self.path)
        self.assert_refused(lambda: load_encoder(torch.nn.Linear(2, 2), self.path))

    def test_notebook_classifier_archive_runs_on_load(self):
        _load_encoder, load_classifier = notebook_weight_loaders()
        self.save_archive(self.path)
        self.assert_refused(lambda: load_classifier(torch.nn.Linear(2, 2), self.path))

    def test_encoder_tensor_checkpoint_still_loads(self):
        model = torch.nn.Linear(2, 2)
        torch.save({"encoder": model.state_dict()}, self.path)
        fresh = torch.nn.Linear(2, 2)
        load_pretrained_vjepa_pt_weights(fresh, self.path)
        self.assertTrue(torch.equal(fresh.weight, model.weight))
        self.assertTrue(torch.equal(fresh.bias, model.bias))

    def test_classifier_tensor_checkpoint_still_loads(self):
        model = torch.nn.Linear(2, 2)
        torch.save({"classifiers": [model.state_dict()]}, self.path)
        fresh = torch.nn.Linear(2, 2)
        load_pretrained_vjepa_classifier_weights(fresh, self.path)
        self.assertTrue(torch.equal(fresh.weight, model.weight))
        self.assertTrue(torch.equal(fresh.bias, model.bias))

    def _replace_after_open(self, load):
        model = torch.nn.Linear(2, 2)
        torch.save({"encoder": model.state_dict(), "classifiers": [model.state_dict()]}, self.path)
        real_open = builtins.open
        swapped = {"done": False}

        def open_and_swap(file, mode="r", *args, **kwargs):
            if (
                not swapped["done"]
                and isinstance(file, (str, os.PathLike))
                and os.path.abspath(file) == os.path.abspath(self.path)
                and "r" in str(mode)
            ):
                handle = real_open(file, mode, *args, **kwargs)
                os.replace(self.payload, self.path)
                swapped["done"] = True
                return handle
            return real_open(file, mode, *args, **kwargs)

        builtins.open = open_and_swap
        try:
            fresh = torch.nn.Linear(2, 2)
            load(fresh, self.path)
        finally:
            builtins.open = real_open
        self.assertTrue(swapped["done"])
        self.assertFalse(os.path.exists(self.marker), "the load read the file again after opening it")
        self.assertTrue(torch.equal(fresh.weight, model.weight))
        self.assertTrue(torch.equal(fresh.bias, model.bias))

    def test_encoder_load_uses_the_bytes_from_the_open_it_checked(self):
        self._replace_after_open(load_pretrained_vjepa_pt_weights)

    def test_classifier_load_uses_the_bytes_from_the_open_it_checked(self):
        self._replace_after_open(load_pretrained_vjepa_classifier_weights)

    def test_notebook_encoder_load_uses_the_bytes_from_the_open_it_checked(self):
        load_encoder, _load_classifier = notebook_weight_loaders()
        self._replace_after_open(load_encoder)

    def test_notebook_classifier_load_uses_the_bytes_from_the_open_it_checked(self):
        _load_encoder, load_classifier = notebook_weight_loaders()
        self._replace_after_open(load_classifier)


if __name__ == "__main__":
    unittest.main()
