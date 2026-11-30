# tests/data/test_clip_key_sheet.py

"""A flags file's global_key is used again when a review sheet or overlay copy is written.

`features` accepts only keys of letters, digits, `.`, `_` and `-`. `sheet` and
`screen_overlays make` do not check again: they copy the key into the page and
into a filename. These tests fail while that key can leave the clips directory
or run as markup. They pass once those commands refuse such a key before
creating, truncating or deleting a file, and before writing it into the page.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from html.parser import HTMLParser

import numpy as np
import pandas as pd

import clip_screen as cs
import screen_overlays as so

HAS_DECODER = importlib.util.find_spec("decord") is not None
HAS_FFMPEG = importlib.util.find_spec("imageio_ffmpeg") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None

# The joined path still starts with the clips directory; resolving `..` leaves it.
TRAVERSAL_KEY = "./../../outside-clip"
MARKUP_KEY = "k'><img src=x onerror=alert(1)>"
PAGE_TAGS = {"meta", "title", "style", "p", "div", "b", "video", "details", "summary", "label", "input", "button",
             "script", "textarea", "br", "html", "head", "body"}


def write_clip(path, frames=4, width=64, height=48):
    import cv2

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height))
    frame = np.zeros((height, width, 3), np.uint8)
    frame[:] = (20, 40, 60)
    for _ in range(frames):
        writer.write(frame)
    writer.release()


def write_flags(path, rows):
    """A completed flags file, as `sheet` and `make` accept one: the parquet and the hash in its info record."""
    pd.DataFrame(rows).to_parquet(path, index=False)
    cs._write_info(path, {})


def videos_outside(root, clips_dir, allowed):
    """Playable copies under `root` whose resolved path is not inside `clips_dir`."""
    clips_dir = os.path.realpath(clips_dir)
    found = []
    for dirpath, _, names in os.walk(root):
        for name in names:
            if not name.endswith(".mp4"):
                continue
            path = os.path.realpath(os.path.join(dirpath, name))
            if path in allowed or path.startswith(clips_dir + os.sep):
                continue
            found.append(path)
    return found


class _Handlers(HTMLParser):
    def __init__(self):
        super().__init__()
        self.bad = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag not in PAGE_TAGS:
            self.bad.append(tag)
        for name, value in attrs:
            if name.lower().startswith("on") and (name.lower(), value) != ("onclick", "exportLabels()"):
                self.bad.append((name, value))


def injected_markup(path):
    parser = _Handlers()
    with open(path, encoding="utf-8") as f:
        parser.feed(f.read())
    return parser.bad


@unittest.skipUnless(HAS_DECODER and HAS_FFMPEG and HAS_CV2, "needs decord, imageio-ffmpeg and cv2")
class TestSheetKey(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.video = os.path.join(self.tmp, "clip.mp4")
        write_clip(self.video)
        self.digest = cs.sha256(self.video)

    def flags(self, key):
        path = os.path.join(self.tmp, "flags.parquet")
        write_flags(path, [{"global_key": key, "decision": "keep", "error": None, "video_path": self.video,
                            "video_sha256": self.digest, "view": "A4C", "acq_category": "bmode"}])
        return path

    def test_parent_directory_key_does_not_write_outside_the_clips_directory(self):
        nest = os.path.join(self.tmp, "nest")
        os.makedirs(nest)
        out = os.path.join(nest, "deeper", "sheet")
        sentinel = os.path.normpath(os.path.join(out, "clips", f".{TRAVERSAL_KEY}.source"))
        os.makedirs(os.path.dirname(sentinel), exist_ok=True)
        with open(sentinel, "wb") as f:
            f.write(b"sentinel")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
            cs.main(["sheet", "--flags", self.flags(TRAVERSAL_KEY), "--out-dir", out, "--n-flagged", "0",
                     "--n-uncertain", "0", "--n-unflagged", "1"])
        self.assertTrue(os.path.isfile(sentinel))
        with open(sentinel, "rb") as f:
            self.assertEqual(f.read(), b"sentinel")
        self.assertEqual(videos_outside(self.tmp, os.path.join(out, "clips"), {os.path.realpath(self.video)}), [])

    def test_markup_key_is_not_a_tag_in_the_review_page(self):
        out = os.path.join(self.tmp, "sheet")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
            cs.main(["sheet", "--flags", self.flags(MARKUP_KEY), "--out-dir", out, "--n-flagged", "0",
                     "--n-uncertain", "0", "--n-unflagged", "1"])
        pages = []
        for dirpath, _, names in os.walk(out if os.path.isdir(out) else self.tmp):
            pages += [os.path.join(dirpath, name) for name in names if name.endswith(".html")]
        for page in pages:
            with open(page, encoding="utf-8") as f:
                self.assertNotIn("<img", f.read())
            self.assertEqual(injected_markup(page), [])


@unittest.skipUnless(HAS_DECODER and HAS_FFMPEG and HAS_CV2, "needs decord, imageio-ffmpeg and cv2")
class TestOverlayKey(unittest.TestCase):
    def test_parent_directory_key_does_not_write_overlay_copies_outside(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        video = os.path.join(tmp, "base.mp4")
        write_clip(video, frames=4, width=80, height=64)
        bbox = [10, 10, 70, 50]
        flags = os.path.join(tmp, "flags.parquet")
        write_flags(flags, [{"global_key": TRAVERSAL_KEY, "patient_id": "p1", "vendor": "GEMS Ultrasound",
                             "video_path": video, "video_sha256": cs.sha256(video), "error": None,
                             "decision": "keep", "region_source": "dicom", "region_bbox": json.dumps(bbox),
                             "fps": 25.0}])
        labels = os.path.join(tmp, "labels.csv")
        pd.DataFrame([{"global_key": TRAVERSAL_KEY, "video_sha256": cs.sha256(video), "still": "no",
                       "measurement": "no", "other_exclusion": "no", "cursor": "no", "note": ""}]).to_csv(
            labels, index=False)
        out = os.path.join(tmp, "nest", "overlays")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
            so.main(["make", "--flags", flags, "--labels", labels, "--out-dir", out])
        self.assertEqual(videos_outside(tmp, os.path.join(out, "clips"), {os.path.realpath(video)}), [])
