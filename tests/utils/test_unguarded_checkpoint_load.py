"""Probe checkpoints must be read as weights. A `best.pt` or `latest.pt` that carries a pickle
callable has to be refused, and the callable must not run, including when the file is replaced
after the finished-probe read and before the read that uses it.

These tests fail while that load still uses pickle. They pass once every load below asks for
weights only.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import torch
import yaml

from evals.video_classification_frozen import eval as probe
from evals.video_classification_frozen import score_validation as scoring
from evals.video_classification_frozen_multi import eval as multi


def record_execution(path):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("executed\n")
    return {"executed": True}


class RunnableCheckpoint:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (record_execution, (self.path,))


class TestUnguardedCheckpointLoad(unittest.TestCase):
    def setUp(self):
        self._weights_only = os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        self._overrides = {key: os.environ.pop(key) for key in list(os.environ) if key.startswith("OVERRIDE_")}
        self.root = tempfile.mkdtemp()
        self.marker = os.path.join(self.root, "executed")
        self.probe_dir = os.path.join(self.root, "probe", "video_classification_frozen", "ef")
        os.makedirs(self.probe_dir)
        self.best = os.path.join(self.probe_dir, "best.pt")
        self.latest = os.path.join(self.probe_dir, "latest.pt")
        self.config = self._config()

    def tearDown(self):
        if self._weights_only is not None:
            os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = self._weights_only
        os.environ.update(self._overrides)

    def _config(self):
        encoder = os.path.join(self.root, "encoder.pt")
        train = os.path.join(self.root, "train.txt")
        val = os.path.join(self.root, "val.txt")
        index = os.path.join(self.root, "index.csv")
        with open(encoder, "wb") as handle:
            handle.write(b"encoder")
        for path in (train, val):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("clip 0\n")
        with open(index, "w", encoding="utf-8") as handle:
            handle.write(
                "split,video_path,study_id,patient_id\n"
                "train,train.mp4,study-train,patient-train\n"
                "val,val.mp4,study-val,patient-val\n"
            )
        return {
            "eval_name": "video_classification_frozen",
            "tag": "ef",
            "folder": os.path.join(self.root, "probe"),
            "model_kwargs": {
                "checkpoint": encoder,
                "module_name": "unused",
                "pretrain_kwargs": {},
                "wrapper_kwargs": {},
            },
            "experiment": {
                "classifier": {"task_type": "regression", "num_targets": 1},
                "data": {
                    "dataset_train": train,
                    "dataset_val": val,
                    "video_index": index,
                    "target_mean": 55.0,
                    "target_std": 10.0,
                },
                "optimization": {
                    "batch_size": 1,
                    "num_epochs": 1,
                    "use_bfloat16": False,
                    "multihead_kwargs": [{"lr": 0.0001, "weight_decay": 0.01}],
                },
            },
        }

    def _finished(self, path):
        torch.save({"epoch": 1, "best_epoch": 1, "best_val_acc": 0.25}, path)

    def _payload(self, path):
        torch.save(RunnableCheckpoint(self.marker), path)

    def assert_refused(self, call):
        raised = None
        try:
            call()
        except Exception as exc:
            raised = exc
        self.assertFalse(
            os.path.exists(self.marker),
            "loading the checkpoint ran code before refusing it",
        )
        self.assertIsNotNone(raised, "a checkpoint that is not weights was accepted")

    def test_score_validation_command_runs_a_replaced_best_pt(self):
        self._finished(self.latest)
        self._payload(self.best)
        config_path = os.path.join(self.root, "probe.yaml")
        with open(config_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config, handle)
        env = os.environ.copy()
        env.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "evals.video_classification_frozen.score_validation",
                "--fname",
                config_path,
                "--devices",
                "cuda:0",
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertFalse(os.path.exists(self.marker), completed.stderr[-2000:])
        self.assertNotEqual(completed.returncode, 0, completed.stdout[-2000:])

    def test_score_validation_runs_a_replaced_latest_pt(self):
        self._payload(self.latest)
        self._finished(self.best)
        self.assert_refused(lambda: scoring.score_validation(self.config))

    def test_score_validation_runs_best_pt_replaced_after_the_finished_check(self):
        self._finished(self.latest)
        self._finished(self.best)
        payload = os.path.join(self.root, "payload.pt")
        self._payload(payload)
        original = torch.load
        swapped = False

        def load_and_replace(file, *args, **kwargs):
            nonlocal swapped
            result = original(file, *args, **kwargs)
            if not swapped and os.path.abspath(str(file)) == os.path.abspath(self.best):
                swapped = True
                os.replace(payload, self.best)
            return result

        torch.load = load_and_replace
        try:
            self.assert_refused(lambda: scoring.score_validation(self.config))
        finally:
            torch.load = original
        self.assertTrue(swapped)

    def test_run_test_runs_best_pt(self):
        self._payload(self.best)
        self.assert_refused(
            lambda: probe.run_test(
                device=None,
                encoder=None,
                classifiers=None,
                dataset=None,
                batch_size=1,
                num_workers=0,
                checkpoint_path=self.best,
                task_type="regression",
                use_bfloat16=False,
                target_mean=55.0,
                target_std=10.0,
                head_names=["head"],
                folder=self.probe_dir,
                rank=0,
                world_size=1,
            )
        )

    def test_resume_runs_latest_pt(self):
        self._payload(self.latest)
        self.assert_refused(
            lambda: probe.load_checkpoint(
                device=None, r_path=self.latest, classifiers=[], opt=[], scaler=None
            )
        )

    def test_restore_best_runs_best_pt(self):
        self._payload(self.best)
        self.assert_refused(lambda: probe.restore_best(self.probe_dir, 1))

    def test_checkpoint_reference_runs_best_pt(self):
        self._payload(self.best)
        self.assert_refused(
            lambda: probe.checkpoint_reference(self.best, "regression", ["head"], {})
        )

    def test_load_pretrained_runs_the_encoder_checkpoint(self):
        encoder = os.path.join(self.root, "pretrained.pt")
        self._payload(encoder)
        self.assert_refused(lambda: probe.load_pretrained(None, encoder))

    def test_multiview_validation_runs_best_pt(self):
        self._payload(self.best)
        self.assert_refused(
            lambda: multi.score_selected_validation(
                device=None,
                encoder=None,
                classifiers=[],
                dataset=None,
                batch_size=1,
                num_workers=0,
                checkpoint_path=self.best,
                use_bfloat16=False,
                target_mean=0.0,
                target_std=1.0,
                head_names=["head"],
                folder=self.probe_dir,
                rank=0,
                world_size=1,
                ranges=(),
                aggregation="mean",
                fingerprint=None,
            )
        )


if __name__ == "__main__":
    unittest.main()
