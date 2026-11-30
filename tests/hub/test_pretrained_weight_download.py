"""Pinned hub weights must be refused when the bytes at the download URL change.

Each public backbone builder downloads a ``.pt`` archive and passes it to
``torch.hub.load_state_dict_from_url``. These tests serve that URL locally and
require both of the following, including on a second load that would reuse a
file left in the hub cache:

- a pickled archive must not run
- a tensor archive must not be installed into the module
"""

import io
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.nn as nn

from src.hub import backbones
from src.hub.backbones import (
    vjepa2_ac_vit_giant,
    vjepa2_vit_giant,
    vjepa2_vit_giant_384,
    vjepa2_vit_huge,
    vjepa2_vit_large,
)

_MARKER_ENV = "ECHOJEPA_WEIGHT_EXEC_MARKER"


def _mark_unpickle():
    Path(os.environ[_MARKER_ENV]).write_text("executed")
    return {"encoder": {}, "predictor": {}}


class _RemoteObject:
    def __reduce__(self):
        return (_mark_unpickle, ())


def _torch_archive(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


class _WeightHandler(BaseHTTPRequestHandler):
    body = b""
    paths = []

    def do_GET(self):
        type(self).paths.append(self.path)
        payload = type(self).body
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        return


class PretrainedWeightDownloadTest(unittest.TestCase):
    ENTRIES = (
        ("vitl", vjepa2_vit_large),
        ("vith", vjepa2_vit_huge),
        ("vitg", vjepa2_vit_giant),
        ("vitg-384", vjepa2_vit_giant_384),
        ("vjepa2-ac-vitg", vjepa2_ac_vit_giant),
    )

    def setUp(self):
        self._saved_env = {
            name: os.environ.get(name)
            for name in ("TORCH_HOME", "TORCH_FORCE_WEIGHTS_ONLY_LOAD", _MARKER_ENV)
        }
        os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        self.marker_dir = TemporaryDirectory()
        self.addCleanup(self.marker_dir.cleanup)

    def tearDown(self):
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_pickled_weight_does_not_run(self):
        body = _torch_archive(_RemoteObject())
        for stem, entry in self.ENTRIES:
            with self.subTest(model=stem):
                self._assert_download_refused(stem, entry, body)

    def test_substituted_tensors_are_not_installed(self):
        body = _torch_archive({"encoder": {}, "predictor": {}})
        for stem, entry in self.ENTRIES:
            with self.subTest(model=stem):
                self._assert_download_refused(stem, entry, body)

    def _assert_download_refused(self, stem, entry, body):
        class Handler(_WeightHandler):
            pass

        Handler.body = body
        Handler.paths = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def _stop_server():
            server.shutdown()
            server.server_close()

        self.addCleanup(_stop_server)
        marker = Path(self.marker_dir.name) / stem
        os.environ[_MARKER_ENV] = str(marker)
        calls = []
        real_load_state_dict = nn.Module.load_state_dict

        def record_load_state_dict(module, state_dict, *args, **kwargs):
            calls.append(module.__class__.__name__)
            return real_load_state_dict(module, state_dict, *args, **kwargs)

        base = f"http://127.0.0.1:{server.server_address[1]}"
        with TemporaryDirectory() as home:
            os.environ["TORCH_HOME"] = home
            with (
                patch.object(backbones, "VJEPA_BASE_URL", base),
                patch.object(nn.Module, "load_state_dict", record_load_state_dict),
            ):
                for _ in range(2):
                    try:
                        entry(pretrained=True, num_frames=2)
                    except Exception:
                        outcome = "raised"
                    else:
                        outcome = "returned"
                    self.assertFalse(marker.exists(), f"{stem} archive ran during load")
                    self.assertEqual(calls, [], f"{stem} archive was installed")
                    self.assertEqual(outcome, "raised", f"{stem} archive was accepted")
        names = [path.rsplit("/", 1)[-1] for path in Handler.paths]
        self.assertTrue(names, f"{stem} weight URL was not requested")
        self.assertTrue(all(stem in name and name.endswith(".pt") for name in names))
