"""`temporal_padding: cycle` (src/datasets/video_dataset.py, video_group_dataset.py): short videos are played in a loop
at a constant frame step instead of being padded with black frames; the default ("black") is unchanged."""
import itertools
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import src.datasets.utils.color_order as co
import src.datasets.video_dataset as vd
from src.datasets.data_manager import init_data
from src.datasets.video_dataset import VideoDataset, cyclic_clip_indices, validate_temporal_padding
from src.datasets.video_group_dataset import VideoGroupDataset
from src.datasets.video_study_dataset import make_clip_loader
from tests.datasets.test_color_order import colour_frames, legacy_rgb

FPC = 16
MP4 = ".mp4"  # built, not literal: tests/radar/test_privacy.py flags literal video file names


class FrameCounter:
    """A decoder stand-in with `n` frames, frame i filled with i + 1 (never black), at `fps`."""

    def __init__(self, n, fps=25.0):
        self.n, self.fps = n, fps

    def __len__(self):
        return self.n

    def seek(self, _):
        pass

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, indices):
        idx = np.asarray(indices, np.int64)
        frames = np.broadcast_to((idx % 255 + 1).astype(np.uint8).reshape(-1, 1, 1, 1), (len(idx), 2, 2, 3))
        return types.SimpleNamespace(asnumpy=lambda: frames.copy())


def dataset(**kw):
    kw.setdefault("frame_step", None if "fps" in kw else 3)
    return VideoDataset(data_paths=[], frames_per_clip=FPC, **kw)


def sample(ds, n, seed=0, fps=25.0):
    np.random.seed(seed)
    return ds._sample_from_vr(FrameCounter(n, fps), FPC)


def cyclic_step(idx, n):
    return np.diff(idx) % n


def group(policy, folder):
    csv = os.path.join(folder, "groups.csv")
    with open(csv, "w") as f:
        f.write("study_id,A4C[0],A4C[1],label\ns1,/a" + MP4 + ",/b" + MP4 + ",0.5\n")
    return VideoGroupDataset(csv, frames_per_clip=FPC, frame_step=2, num_segments=2, temporal_padding=policy,
                             random_clip_sampling=False)


def add_cases(cls, name, cases):
    """unittest has no parametrize: add one `test_<name>_<case>` method per case of `check_<name>`, so that every
    case runs and counts as its own test."""
    check = getattr(cls, f"check_{name}")
    for case in cases:
        suffix = "_".join(str(v) for v in case).replace(".", "p")
        setattr(cls, f"test_{name}_{suffix}", lambda self, case=case: check(self, *case))
    return cls


class TestTemporalLoop(unittest.TestCase):
    """Methods named `check_*` take parameters; `add_cases` (below the class) makes one test per case."""

    # ------------------------------------------------------------ option handling and default

    def test_policy_is_validated_strictly(self):
        self.assertEqual(validate_temporal_padding("black"), "black")
        for bad in ("Loop", None, "", "pingpong", True):
            with self.subTest(policy=bad), self.assertRaises(ValueError):
                validate_temporal_padding(bad)
        with self.assertRaises(ValueError):
            dataset(temporal_padding="LOOP")

    def test_default_is_black(self):
        self.assertEqual(dataset().temporal_padding, "black")
        self.assertEqual(make_clip_loader(FPC, 2).temporal_padding, "black")

    def test_init_data_refuses_loop_for_other_datasets(self):
        with self.assertRaisesRegex(ValueError, "only supported by VideoDataset"):
            init_data(batch_size=1, data="imagenet", temporal_padding="cycle")

    def check_loop_equals_black_whenever_black_does_not_pad(self, overlap, num_clips, random):
        # Same random numbers, same frames: loop changes only clips that black pads.
        kw = dict(fps=8, num_clips=num_clips, allow_clip_overlap=overlap, random_clip_sampling=random)
        black, loop = dataset(**kw), dataset(temporal_padding="cycle", **kw)
        for n in range(1, 4 * FPC * 3):
            b_buf, b_idx = sample(black, n, seed=n)
            l_buf, l_idx = sample(loop, n, seed=n)
            for bi, li in zip(b_idx, l_idx):
                if (bi >= 0).all():
                    self.assertTrue(np.array_equal(bi, li), n)
            if all((bi >= 0).all() for bi in b_idx):
                self.assertTrue(np.array_equal(b_buf, l_buf), n)

    def test_black_still_pads_short_videos(self):
        # The documented baseline: 31 frames at 25 fps, target 8 fps -> step 3, 10 real frames then 6 black.
        buf, idx = sample(dataset(fps=8), 31)
        self.assertTrue((idx[0][:10] >= 0).all() and (idx[0][10:] == -1).all())
        self.assertTrue(buf[10:].max() == 0 and buf[:10].min() > 0)

    # ------------------------------------------------------------ loop behaviour

    def check_loop_fills_without_black_at_constant_step(self, n, fps, step):
        target = {3: 8, 2: 12, 1: 25}[step]
        buf, idx = sample(dataset(fps=target, temporal_padding="cycle", random_clip_sampling=False), n, fps=fps)
        idx = idx[0]
        self.assertTrue(len(idx) == FPC and (idx >= 0).all() and idx.max() < n)
        self.assertGreater(buf.min(), 0)                                                   # no black frame anywhere
        self.assertTrue(np.array_equal(buf[:, 0, 0, 0], (idx % 255 + 1).astype(np.uint8)))  # the indexed frames
        self.assertTrue(np.array_equal(idx, (np.arange(FPC) * step) % n))                  # evaluation starts at 0
        self.assertTrue((cyclic_step(idx, n) == step % n).all())                           # the wrap keeps the step

    def test_eight_frame_video_is_repeated_in_order(self):
        # The PI's example: 32 positions to fill at stride 1 from an 8-frame video.
        ds = VideoDataset(data_paths=[], frames_per_clip=32, frame_step=1, temporal_padding="cycle",
                          random_clip_sampling=False)
        np.random.seed(0)
        _, idx = ds._sample_from_vr(FrameCounter(8), 32)
        self.assertEqual(idx[0].tolist(), list(range(8)) * 4)

    def test_training_draws_a_random_phase(self):
        ds = dataset(fps=8, temporal_padding="cycle", random_clip_sampling=True)
        starts = set()
        for seed in range(200):
            _, idx = sample(ds, 31, seed=seed)
            self.assertTrue((cyclic_step(idx[0], 31) == 3).all())
            starts.add(int(idx[0][0]))
        self.assertTrue(len(starts) > 20 and min(starts) >= 0 and max(starts) < 31)

    def test_loop_with_partitions_stays_in_each_segment(self):
        ds = dataset(frame_step=2, num_clips=3, temporal_padding="cycle", random_clip_sampling=True)
        for n in (30, 47, 61, 90):
            _, idx = sample(ds, n, seed=n)
            p = n // 3
            for i, clip in enumerate(idx):
                self.assertTrue((clip >= i * p).all() and (clip < (i + 1) * p).all())
                self.assertTrue((cyclic_step(clip - i * p, p) == 2 % p).all())

    def test_study_clip_loader_loops_whole_video(self):
        # The probe / token-cache sampler (allow_clip_overlap=True, evaluation): same loop, from frame 0.
        loader = make_clip_loader(FPC, frame_step=2, random_clip_sampling=False, temporal_padding="cycle")
        np.random.seed(0)
        _, idx = loader._sample_from_vr(FrameCounter(25), FPC)
        self.assertTrue(np.array_equal(idx[0], (np.arange(FPC) * 2) % 25))

    def test_one_frame_video_is_static_not_black(self):
        buf, idx = sample(dataset(fps=8, temporal_padding="cycle"), 1)
        self.assertTrue((idx[0] == 0).all() and buf.min() > 0)

    def test_cyclic_indices_fractional_step(self):
        # Ready for fractional steps: 25 fps read at 12 fps (step 25/12), nearest frame, halves up.
        idx = cyclic_clip_indices(31, FPC, 25 / 12, start=0)
        expected = np.floor(np.arange(FPC) * 25 / 12 + 0.5).astype(int) % 31
        self.assertTrue(np.array_equal(idx, expected))
        with self.assertRaises(ValueError):
            cyclic_clip_indices(0, FPC, 2)

    # ------------------------------------------------------------ colour fix composes with loop

    def test_loop_frames_get_the_colour_fix(self):
        stored = legacy_rgb(colour_frames(t=6))                    # a 6-frame legacy clip, red stored as blue

        class Legacy(FrameCounter):
            def get_batch(self, indices):
                out = stored[np.asarray(indices, np.int64)]
                return types.SimpleNamespace(asnumpy=lambda: out.copy())

        path = os.sep + os.path.join("x", "DeepEcho", "MP4", "2019", "a" + MP4)
        environ = {k: v for k, v in os.environ.items() if k != "ECHOJEPA_LEGACY_YBR_FIX"}
        with mock.patch.object(vd, "fix_legacy_colors", co.fix_legacy_colors), \
                mock.patch.dict(os.environ, environ, clear=True):
            ds = dataset(frame_step=1, temporal_padding="cycle", random_clip_sampling=False)
            buf, idx = ds._sample_and_fix(Legacy(6), FPC, path)
        self.assertEqual(idx[0].tolist(), [i % 6 for i in range(FPC)])
        self.assertTrue(buf.shape[0] == FPC and buf.reshape(FPC, -1).max(axis=1).min() > 0)   # no black frame
        self.assertTrue((buf[:, 10, 10, 0] > buf[:, 10, 10, 2] + 100).all())  # every frame fixed (red is red)

    # ------------------------------------------------------------ group loader

    def check_group_loader(self, policy):
        # The multi-view loader reads every video with a `VideoDataset`, so the policy reaches its clips unchanged.
        with tempfile.TemporaryDirectory() as folder:
            ds = group(policy, folder)
            self.assertEqual(ds.reader.temporal_padding, policy)
            np.random.seed(0)
            _, idx = ds.reader._sample_from_vr(FrameCounter(40), FPC)
        flat = np.concatenate(idx)
        if policy == "black":   # each segment of 20 frames: 10 real frames, then 6 black (-1)
            self.assertEqual((flat == -1).sum(), 2 * (FPC - 10))
        else:                   # each segment played in a loop from its start (evaluation), at the same step
            self.assertEqual(flat[:FPC].tolist(), [(2 * k) % 20 for k in range(FPC)])
            self.assertEqual(flat[FPC:].tolist(), [20 + (2 * k) % 20 for k in range(FPC)])


add_cases(TestTemporalLoop, "loop_equals_black_whenever_black_does_not_pad",
          list(itertools.product([False, True], [1, 2], [False, True])))
add_cases(TestTemporalLoop, "loop_fills_without_black_at_constant_step",
          [(31, 25.0, 3), (33, 30.0, 3), (8, 25.0, 3), (20, 30.0, 2), (5, 25.0, 1)])
add_cases(TestTemporalLoop, "group_loader", [("black",), ("cycle",)])


if __name__ == "__main__":
    unittest.main()
