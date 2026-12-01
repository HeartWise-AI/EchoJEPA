# tests/utils/test_echoprime_candidate_pickle.py

"""Constructing EchoPrime must not run code from its candidate tables.

`EchoPrime.__init__` reads `model_data/candidates_data/candidate_reports.pkl`,
`model_data/candidates_data/candidate_labels.pkl`, and
`assets/section_to_phenotypes.pkl` with `pandas.read_pickle`. The vendored
readme tells a researcher to unpack the v1.0.0 model archive into that
`model_data` tree and construct `EchoPrime`, which is what `test.py` and
`EchoPrimeDemo.ipynb` do. These tests put a pickle whose reduction runs a
command at each of those paths and construct `EchoPrime`. They fail while that
command runs.
"""

import os
import pickle
import shlex
import shutil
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

CANDIDATE_REPORTS = os.path.join("model_data", "candidates_data", "candidate_reports.pkl")
CANDIDATE_LABELS = os.path.join("model_data", "candidates_data", "candidate_labels.pkl")
SECTION_PHENOTYPES = os.path.join("assets", "section_to_phenotypes.pkl")

# Idle unless the reopen test arms it. An audit hook cannot be removed.
_REOPEN = {"armed": False, "opens": 0, "link": None, "payload": None}


def _audit_reopen(event, args):
    if not _REOPEN["armed"] or event != "open" or not args:
        return
    path = args[0]
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    elif isinstance(path, int):
        return
    else:
        path = os.fspath(path)
    if os.path.basename(path) != os.path.basename(_REOPEN["link"] or ""):
        return
    _REOPEN["opens"] += 1
    if _REOPEN["opens"] == 2:
        os.remove(_REOPEN["link"])
        os.symlink(_REOPEN["payload"], _REOPEN["link"])


sys.addaudithook(_audit_reopen)


def _command_pickle(marker):
    """Pickle that runs a command when it is reduced."""

    class Marker:
        def __reduce__(self):
            return (os.system, (f"touch {shlex.quote(marker)}",))

    return pickle.dumps(Marker(), protocol=4)


def _plain_pickle(value):
    return pickle.dumps(value, protocol=4)


class EchoPrimeCandidatePickleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.mkdtemp()
        cls._write_layout(cls.workspace)
        os.makedirs(os.path.join(cls.workspace, "model_data", "weights"), exist_ok=True)
        encoder = torchvision.models.video.mvit_v2_s()
        encoder.head[-1] = torch.nn.Linear(encoder.head[-1].in_features, 512)
        torch.save(encoder.state_dict(), os.path.join(cls.workspace, "model_data", "weights", "echo_prime_encoder.pt"))
        classifier = torchvision.models.convnext_base()
        classifier.classifier[-1] = torch.nn.Linear(classifier.classifier[-1].in_features, 11)
        torch.save(
            classifier.state_dict(),
            os.path.join(cls.workspace, "model_data", "weights", "view_classifier.pt"),
        )
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.workspace, ignore_errors=True)
        utils_mod = sys.modules.get("utils")
        utils_file = getattr(utils_mod, "__file__", "") or ""
        if utils_file.startswith(ECHO_ROOT):
            del sys.modules["utils"]
        for name in list(sys.modules):
            if name == "echo_prime" or name.startswith("echo_prime."):
                del sys.modules[name]
        sys.path[:] = [entry for entry in sys.path if entry != ECHO_ROOT]

    @staticmethod
    def _write_layout(root):
        assets = os.path.join(root, "assets")
        candidates = os.path.join(root, "model_data", "candidates_data")
        os.makedirs(assets, exist_ok=True)
        os.makedirs(candidates, exist_ok=True)
        with open(os.path.join(assets, "per_section.json"), "w", encoding="utf-8") as handle:
            handle.write("{}")
        with open(os.path.join(assets, "all_phr.json"), "w", encoding="utf-8") as handle:
            handle.write('{"Left Ventricle": {"size": ["normal left ventricle."]}}')
        with open(os.path.join(assets, "MIL_weights.csv"), "w", encoding="utf-8") as handle:
            handle.write("Section,A2C\nLeft Ventricle,1.0\n")
        with open(os.path.join(candidates, "candidate_studies.csv"), "w", encoding="utf-8") as handle:
            handle.write("Study\nS1\n")
        torch.save(torch.zeros(1, 4), os.path.join(candidates, "candidate_embeddings_p1.pt"))
        torch.save(torch.zeros(1, 4), os.path.join(candidates, "candidate_embeddings_p2.pt"))

    def _echo_prime(self):
        if ECHO_ROOT not in sys.path:
            sys.path.insert(0, ECHO_ROOT)
        os.environ.setdefault("MPLBACKEND", "Agg")
        import echo_prime

        return echo_prime.EchoPrime

    def _plant(self, reports, labels, phenotypes):
        files = {
            CANDIDATE_REPORTS: reports,
            CANDIDATE_LABELS: labels,
            SECTION_PHENOTYPES: phenotypes,
        }
        for relative, payload in files.items():
            path = os.path.join(self.workspace, relative)
            if os.path.islink(path) or os.path.exists(path):
                os.remove(path)
            with open(path, "wb") as handle:
                handle.write(payload)

    def _construct(self):
        previous = os.getcwd()
        os.chdir(self.workspace)
        try:
            try:
                self._echo_prime()()
            except Exception:
                return
        finally:
            os.chdir(previous)

    def test_candidate_reports_pickle_does_not_run_a_command(self):
        marker = os.path.join(self.workspace, "reports-ran")
        self._plant(_command_pickle(marker), _plain_pickle({}), _plain_pickle({}))
        self._construct()
        self.assertFalse(os.path.exists(marker), CANDIDATE_REPORTS)

    def test_candidate_labels_pickle_does_not_run_a_command(self):
        marker = os.path.join(self.workspace, "labels-ran")
        self._plant(_plain_pickle([]), _command_pickle(marker), _plain_pickle({}))
        self._construct()
        self.assertFalse(os.path.exists(marker), CANDIDATE_LABELS)

    def test_section_phenotypes_pickle_does_not_run_a_command(self):
        marker = os.path.join(self.workspace, "sections-ran")
        self._plant(_plain_pickle([]), _plain_pickle({}), _command_pickle(marker))
        self._construct()
        self.assertFalse(os.path.exists(marker), SECTION_PHENOTYPES)

    def test_reopened_candidate_reports_pickle_does_not_run_a_command(self):
        """A check that reads the path, then opens it again, still must not run the command.

        The first open sees an inert pickle. The second open of the same path
        sees the command pickle. The constructor today opens the file once, so
        this stays quiet until a later load reads the path again.
        """
        marker = os.path.join(self.workspace, "reopen-ran")
        benign = os.path.join(self.workspace, "reports-benign.pkl")
        payload = os.path.join(self.workspace, "reports-payload.pkl")
        link = os.path.join(self.workspace, CANDIDATE_REPORTS)
        with open(benign, "wb") as handle:
            handle.write(_plain_pickle([]))
        with open(payload, "wb") as handle:
            handle.write(_command_pickle(marker))
        self._plant(_plain_pickle([]), _plain_pickle({}), _plain_pickle({}))
        os.remove(link)
        os.symlink(benign, link)
        _REOPEN["opens"] = 0
        _REOPEN["link"] = link
        _REOPEN["payload"] = payload
        _REOPEN["armed"] = True
        try:
            self._construct()
        finally:
            _REOPEN["armed"] = False
        self.assertFalse(os.path.exists(marker), CANDIDATE_REPORTS)


if __name__ == "__main__":
    unittest.main()
