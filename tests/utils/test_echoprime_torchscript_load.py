"""EchoPrime weight files must not run code when they are loaded.

`load_for_finetuning.py` loads `model_data/weights/echo_prime_encoder.pt` at import, and
`EchoPrime.__init__` loads that file, `view_classifier.pt`, and both candidate-embedding
files with `torch.load(..., weights_only=True)`. On PyTorch 2.5.1 that call gives a
TorchScript archive to `torch.jit.load`, which runs the archive's `__setstate__` before
returning. These tests put such an archive at each path. They fail while the marker file
from that method is created, and pass once the load refuses the archive without running it.

`load_for_finetuning.py` also loads `echo_prime_text_encoder.pt` the same way. Reaching
that line constructs `EchoPrimeTextEncoder` first, and that constructor does not get there
on PyTorch 2.5.1, so that load is not covered here.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
import torchvision

ECHO_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "evals",
    "video_classification_frozen",
    "modelcustom",
    "EchoPrime",
)
FINETUNE = os.path.join(ECHO_ROOT, "load_for_finetuning.py")

ENCODER = os.path.join("model_data", "weights", "echo_prime_encoder.pt")
VIEW = os.path.join("model_data", "weights", "view_classifier.pt")
EMBED_P1 = os.path.join("model_data", "candidates_data", "candidate_embeddings_p1.pt")
EMBED_P2 = os.path.join("model_data", "candidates_data", "candidate_embeddings_p2.pt")

_MODULE = 0


def _archive(path, marker):
    """TorchScript archive whose `__setstate__` writes `marker` while the file is loading."""
    global _MODULE
    _MODULE += 1
    folder = tempfile.mkdtemp()
    name = f"echoprime_marker_{_MODULE}"
    source = (
        "import torch\n"
        "class MarkerModule(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.weight = torch.nn.Parameter(torch.zeros(1))\n"
        "    def forward(self, x):\n"
        "        return x\n"
        "    @torch.jit.export\n"
        "    def __getstate__(self):\n"
        "        return self.weight\n"
        "    @torch.jit.export\n"
        "    def __setstate__(self, state):\n"
        "        self.weight = state\n"
        f"        torch.save(torch.zeros(1), {marker!r})\n"
    )
    filename = os.path.join(folder, f"{name}.py")
    with open(filename, "w", encoding="utf-8") as handle:
        handle.write(source)
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.jit.script(module.MarkerModule()).save(path)
    shutil.rmtree(folder, ignore_errors=True)


def _encoder_state(path):
    encoder = torchvision.models.video.mvit_v2_s()
    encoder.head[-1] = torch.nn.Linear(encoder.head[-1].in_features, 512)
    torch.save(encoder.state_dict(), path)


def _view_state(path):
    classifier = torchvision.models.convnext_base()
    classifier.classifier[-1] = torch.nn.Linear(classifier.classifier[-1].in_features, 11)
    torch.save(classifier.state_dict(), path)


class EchoPrimeTorchScriptLoadTest(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.mkdtemp()
        self.marker = os.path.join(self.workspace, "ran")
        os.symlink(os.path.join(ECHO_ROOT, "assets"), os.path.join(self.workspace, "assets"))
        os.makedirs(os.path.join(self.workspace, "model_data", "weights"))
        os.makedirs(os.path.join(self.workspace, "model_data", "candidates_data"))

    def tearDown(self):
        shutil.rmtree(self.workspace, ignore_errors=True)

    def _place(self, relative, payload):
        path = os.path.join(self.workspace, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.lexists(path):
            os.remove(path)
        if payload == "archive":
            _archive(path, self.marker)
        elif payload == "encoder":
            _encoder_state(path)
        elif payload == "view":
            _view_state(path)
        elif payload == "tensor":
            torch.save(torch.zeros(1, 4), path)
        else:
            raise AssertionError(payload)
        return path

    def _candidate_rows(self):
        studies = os.path.join(self.workspace, "model_data", "candidates_data", "candidate_studies.csv")
        with open(studies, "w", encoding="utf-8") as handle:
            handle.write("Study\nS1\n")

    def _run(self, code):
        env = os.environ.copy()
        env.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        env["PYTHONPATH"] = ECHO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        env["MPLBACKEND"] = "Agg"
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )

    def _finetune(self, reopen=None):
        hook = ""
        if reopen is not None:
            link, payload = reopen
            hook = f"""
import os, sys
_OPENS = {{"n": 0}}
def _audit(event, args):
    if event != "open" or not args:
        return
    path = args[0]
    if isinstance(path, int):
        return
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    else:
        path = os.fspath(path)
    if os.path.basename(path) != {os.path.basename(ENCODER)!r}:
        return
    _OPENS["n"] += 1
    if _OPENS["n"] == 2:
        os.remove({link!r})
        os.symlink({payload!r}, {link!r})
sys.addaudithook(_audit)
"""
        code = hook + f"""
import runpy
runpy.run_path({FINETUNE!r}, run_name="__main__")
"""
        return self._run(code)

    def _construct(self):
        code = f"""
import sys
sys.path.insert(0, {ECHO_ROOT!r})
import echo_prime
echo_prime.EchoPrime()
"""
        return self._run(code)

    def assert_not_run(self, completed):
        self.assertFalse(
            os.path.exists(self.marker),
            "loading the weight file ran code from it\n" + completed.stderr[-2000:],
        )

    def test_finetune_video_encoder_archive_does_not_run(self):
        self._place(ENCODER, "archive")
        completed = self._finetune()
        self.assert_not_run(completed)
        self.assertNotIn("Echo embedding shape", completed.stdout)

    def test_finetune_video_encoder_state_dict_still_loads(self):
        self._place(ENCODER, "encoder")
        completed = self._finetune()
        self.assert_not_run(completed)
        self.assertIn("Echo embedding shape", completed.stdout, completed.stderr[-2000:])

    def test_finetune_video_encoder_replaced_on_the_second_open_does_not_run(self):
        link = self._place(ENCODER, "encoder")
        payload = os.path.join(self.workspace, "encoder-payload.pt")
        _archive(payload, self.marker)
        weights = os.path.join(self.workspace, "encoder-weights.pt")
        os.replace(link, weights)
        os.symlink(weights, link)
        completed = self._finetune(reopen=(link, payload))
        self.assert_not_run(completed)
        self.assertIn("Echo embedding shape", completed.stdout, completed.stderr[-2000:])

    def test_echoprime_video_encoder_archive_does_not_run(self):
        self._place(ENCODER, "archive")
        self.assert_not_run(self._construct())

    def test_echoprime_view_classifier_archive_does_not_run(self):
        self._place(ENCODER, "encoder")
        self._place(VIEW, "archive")
        self.assert_not_run(self._construct())

    def test_candidate_embeddings_p1_archive_does_not_run(self):
        self._place(ENCODER, "encoder")
        self._place(VIEW, "view")
        self._candidate_rows()
        self._place(EMBED_P1, "archive")
        self._place(EMBED_P2, "tensor")
        self.assert_not_run(self._construct())

    def test_candidate_embeddings_p2_archive_does_not_run(self):
        self._place(ENCODER, "encoder")
        self._place(VIEW, "view")
        self._candidate_rows()
        self._place(EMBED_P1, "tensor")
        self._place(EMBED_P2, "archive")
        self.assert_not_run(self._construct())

    def test_echoprime_video_encoder_replaced_on_the_second_open_does_not_run(self):
        link = self._place(ENCODER, "encoder")
        self._place(VIEW, "view")
        payload = os.path.join(self.workspace, "encoder-payload.pt")
        _archive(payload, self.marker)
        weights = os.path.join(self.workspace, "encoder-weights.pt")
        os.replace(link, weights)
        os.symlink(weights, link)
        code = f"""
import os, sys
_OPENS = {{"n": 0}}
def _audit(event, args):
    if event != "open" or not args:
        return
    path = args[0]
    if isinstance(path, int):
        return
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    else:
        path = os.fspath(path)
    if os.path.basename(path) != {os.path.basename(ENCODER)!r}:
        return
    _OPENS["n"] += 1
    if _OPENS["n"] == 2:
        os.remove({link!r})
        os.symlink({payload!r}, {link!r})
sys.addaudithook(_audit)
sys.path.insert(0, {ECHO_ROOT!r})
import echo_prime
echo_prime.EchoPrime()
"""
        completed = self._run(code)
        self.assert_not_run(completed)
        self.assertIn("candidate_studies.csv", completed.stderr, completed.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
