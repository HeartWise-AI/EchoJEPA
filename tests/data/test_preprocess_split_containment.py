# tests/data/test_preprocess_split_containment.py

"""The split column of the preprocessing CSV must not choose a path outside the output directory.

`data/preprocess.py` reads that column and joins it under `--output-dir` before creating the
directory and writing the resized MP4. These tests fail while a split can create that directory
or file outside the output directory. They pass once the script refuses the split before creating
or replacing anything, including when a path component inside the output directory is a symlink.
A split of train, val, or test still writes the resized video under the output directory.
"""

import contextlib
import io
import os
import runpy
import shutil
import sys
import tempfile
import types
import unittest

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "data", "preprocess.py")
FILENAME = "clip.mp4"


def _video(path):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (16, 16))
    frame = np.full((16, 16, 3), 40, np.uint8)
    for _ in range(3):
        writer.write(frame)
    writer.release()


def _contained(root, path):
    root = os.path.realpath(root)
    path = os.path.realpath(path)
    return path == root or path.startswith(root + os.sep)


class TestPreprocessSplitContainment(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.output = os.path.join(self.root, "output")
        self.input = os.path.join(self.root, "input")
        os.makedirs(self.output)
        os.makedirs(self.input)
        self.source = os.path.join(self.root, "source.mp4")
        _video(self.source)
        self.download = os.path.join("/tmp", FILENAME)

    def tearDown(self):
        if os.path.isfile(self.download):
            os.remove(self.download)
        self.tmp.cleanup()

    def _run(self, rows):
        with open(os.path.join(self.input, "chunk.csv"), "w", encoding="utf-8") as handle:
            for uri, split in rows:
                handle.write(f"{uri},{split}\n")
        source = self.source

        class _S3:
            def download_file(self, bucket, key, filename):
                # Same contract as boto3's download_file: object bytes land at Filename.
                shutil.copy(source, filename)

        fake = types.ModuleType("boto3")
        fake.client = lambda service: _S3()
        saved_boto3 = sys.modules.get("boto3")
        saved_argv = sys.argv
        sys.modules["boto3"] = fake
        sys.argv = ["preprocess.py", "--input-dir", self.input, "--output-dir", self.output]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(SCRIPT, run_name="__main__")
        except (Exception, SystemExit):
            # A refusal may raise or exit. A write that already happened still fails below.
            pass
        finally:
            sys.argv = saved_argv
            if saved_boto3 is None:
                sys.modules.pop("boto3", None)
            else:
                sys.modules["boto3"] = saved_boto3

    def _assert_absent(self, path):
        self.assertFalse(os.path.lexists(path), path)

    def test_parent_segment_does_not_leave_the_output_directory(self):
        outside = os.path.join(self.root, "outside")
        self._run([("s3://example-bucket/videos/clip.mp4", "../outside")])
        self._assert_absent(outside)
        self._assert_absent(os.path.join(outside, "a4c", FILENAME))

    def test_nested_parent_segment_does_not_leave_the_output_directory(self):
        outside = os.path.join(self.root, "outside")
        self._run([("s3://example-bucket/videos/clip.mp4", "legit/../../outside")])
        self._assert_absent(outside)
        self._assert_absent(os.path.join(outside, "a4c", FILENAME))

    def test_absolute_split_does_not_leave_the_output_directory(self):
        outside = os.path.join(self.root, "absolute")
        self._run([("s3://example-bucket/videos/clip.mp4", outside)])
        self._assert_absent(outside)
        self._assert_absent(os.path.join(outside, "a4c", FILENAME))

    def test_symlink_component_does_not_leave_the_output_directory(self):
        outside = os.path.join(self.root, "linked")
        os.makedirs(outside)
        os.symlink(outside, os.path.join(self.output, "alias"))
        self._run([("s3://example-bucket/videos/clip.mp4", "alias")])
        self._assert_absent(os.path.join(outside, "a4c"))
        self._assert_absent(os.path.join(outside, "a4c", FILENAME))

    def test_allowed_split_writes_the_resized_video_inside_the_output_directory(self):
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                self._run([("s3://example-bucket/videos/clip.mp4", split)])
                written = os.path.join(self.output, split, "a4c", FILENAME)
                self.assertTrue(os.path.isfile(written), written)
                self.assertTrue(_contained(self.output, written), written)
                capture = cv2.VideoCapture(written)
                ok, frame = capture.read()
                capture.release()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (224, 224, 3))


if __name__ == "__main__":
    unittest.main()
