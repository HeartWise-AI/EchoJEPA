"""A weight-only load must not run code embedded in the file.

The caption-feature cache and the view-classifier weight loader read with
`weights_only=True`, then call `get` or `items` on the object that came back.
On the pinned PyTorch those calls run a TorchScript archive before the cache key
is compared or the state dict is used, and before a hash of the same path is
checked again. These tests fail while that code runs. They pass once the load
refuses the archive and leaves no side effect. A cache of tensors still loads.
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import pandas as pd
import torch

from evals.radar_frozen.train import prepare_caption_features
from evals.view_classifier import mvit
from src.models.radar.frozen_text import text_sha256
from src.models.radar.text_encoder import build_text_encoder

FROZEN = {
    "backbone": "tiny",
    "vocab_size": 200,
    "hidden_size": 16,
    "num_layers": 2,
    "num_heads": 2,
    "max_length": 32,
    "frozen": True,
    "pooling": "mean",
}


class ArchiveGet(torch.nn.Module):
    """TorchScript stand-in for a caption cache: `get` writes a marker, then returns."""

    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    def forward(self, x):
        return x

    @torch.jit.export
    def get(self, key: str) -> str:
        torch.save(torch.zeros(1), self.marker)
        return "ran"


class ArchiveItems(torch.nn.Module):
    """TorchScript stand-in for a view-classifier state dict: `items` writes a marker."""

    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    def forward(self, x):
        return x

    @torch.jit.export
    def items(self):
        torch.save(torch.zeros(1), self.marker)
        return [("weight", torch.zeros(1))]


class TestWeightOnlyArchiveLoad(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.marker = os.path.join(self.root, "ran.pt")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def assert_not_run(self, call):
        try:
            call()
        except Exception:
            pass
        self.assertFalse(os.path.exists(self.marker), "loading the file ran code from it")

    def frozen_tokenizer(self, cache):
        _encoder, tokenizer = build_text_encoder(dict(FROZEN), proj_dim=8, cache_dir=cache)
        return tokenizer

    def test_caption_feature_cache_runs_code_before_the_key_is_compared(self):
        cache = os.path.join(self.root, "text_cache")
        os.makedirs(cache)
        tokenizer = self.frozen_tokenizer(cache)
        torch.jit.script(ArchiveGet(self.marker)).save(tokenizer.store.path)
        captions = pd.DataFrame({"caption": ["Left ventricle is normal."]})
        self.assert_not_run(
            lambda: prepare_caption_features(tokenizer, captions, torch.device("cpu"), 0, 1)
        )

    def test_a_tensor_caption_cache_still_loads(self):
        cache = os.path.join(self.root, "text_cache")
        os.makedirs(cache)
        tokenizer = self.frozen_tokenizer(cache)
        caption = "Left ventricle is normal."
        prepare_caption_features(
            tokenizer, pd.DataFrame({"caption": [caption]}), torch.device("cpu"), 0, 1
        )
        again = self.frozen_tokenizer(cache)
        again.store._read_disk()
        self.assertIn(text_sha256(caption), again.store._disk_rows)
        self.assertEqual(again.store._disk_features.shape[0], len(again.store._disk_rows))

    def test_view_classifier_weights_run_code_with_no_expected_hash(self):
        path = os.path.join(self.root, "model.pt")
        torch.jit.script(ArchiveItems(self.marker)).save(path)
        self.assert_not_run(lambda: mvit.load_original(path))

    def test_view_classifier_weights_run_code_when_the_hash_matches(self):
        path = os.path.join(self.root, "model.pt")
        torch.jit.script(ArchiveItems(self.marker)).save(path)
        digest = mvit.file_sha256(path)
        self.assert_not_run(lambda: mvit.load_original(path, digest))

    def test_view_classifier_weights_run_code_if_replaced_after_the_hash(self):
        path = os.path.join(self.root, "model.pt")
        payload = os.path.join(self.root, "payload.pt")
        torch.save({"weight": torch.zeros(1)}, path)
        torch.jit.script(ArchiveItems(self.marker)).save(payload)
        expected = mvit.file_sha256(path)
        real = mvit.file_sha256

        def hash_then_replace(checked):
            digest = real(checked)
            if os.path.abspath(checked) == os.path.abspath(path):
                os.replace(payload, path)
            return digest

        with mock.patch("evals.view_classifier.mvit.file_sha256", hash_then_replace):
            self.assert_not_run(lambda: mvit.load_original(path, expected))
