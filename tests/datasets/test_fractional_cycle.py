# tests/datasets/test_fractional_cycle.py

"""`temporal_padding: cycle` with `fractional_frame_step` (encoder v3): a video too short for a whole clip is read
from its segment played in a loop at the fractional step, by the rule the whole-step sampler applies to whole steps
(`cyclic_clip_indices`, the same segment, a random phase in training, frame 0 in evaluation). Checked: with a whole
step the indices equal the whole-step sampler's cycle for every video both samplers find short; no black frame; the
index sequence of a 31-frame 25 fps loop read at 12 fps; the monitor's and the probes' clip loaders accept it; the
pretraining resume record does not involve the padding, so v2 checkpoints resume as before."""

import os
import tempfile
import types
import unittest

import numpy as np

from app.vjepa_2_1.monitor import MonitorClips
from src.datasets.utils import frame_sampling as fs
from src.datasets.video_dataset import VideoDataset, cyclic_clip_indices
from src.datasets.video_study_dataset import make_clip_loader

FPC = 16


class Reader:
    """A decoder stand-in: `n` frames at `fps`; frame i is filled with (i % 250) + 1, so never black."""

    def __init__(self, n, fps):
        self.n, self.fps = n, fps

    def __len__(self):
        return self.n

    def get_avg_fps(self):
        return self.fps

    def seek(self, _):
        pass

    def get_batch(self, indices):
        frames = np.stack([np.full((2, 2, 3), int(i) % 250 + 1, np.uint8) for i in indices])
        return types.SimpleNamespace(asnumpy=lambda: frames)


def sample(fractional, n, native_fps, target_fps=12, seed=0, **kw):
    ds = VideoDataset(data_paths=[], frames_per_clip=FPC, fps=target_fps, frame_step=None, temporal_padding="cycle",
                      fractional_frame_step=fractional, **kw)
    np.random.seed(seed)
    buffer, clip_indices = ds._sample_from_vr(Reader(n, native_fps), FPC)
    return buffer, [np.asarray(c).tolist() for c in clip_indices]


class TestFractionalCycle(unittest.TestCase):

    def test_a_whole_step_gives_the_whole_step_samplers_cycle(self):
        # 24 fps read at 12 fps: the whole-step sampler's step ceil(24) // 12 = 2 and the fractional step 24 / 12 = 2.
        # Both samplers find a video short when it cannot hold a whole clip under either rule: n <= (16 - 1) x 2.
        for random in (False, True):
            for num_clips, overlap in ((1, False), (2, False), (2, True)):
                for n in range(1, (FPC - 1) * 2 + 1):
                    if not overlap and n // num_clips > (FPC - 1) * 2:
                        continue
                    with self.subTest(n=n, random=random, num_clips=num_clips, overlap=overlap):
                        kw = dict(random_clip_sampling=random, num_clips=num_clips, allow_clip_overlap=overlap)
                        whole = sample(False, n, 24.0, seed=n, **kw)[1]
                        exact = sample(True, n, 24.0, seed=n, **kw)[1]
                        self.assertEqual(exact, whole)

    def test_no_black_frame_and_a_short_loop_at_12_fps(self):
        buffer, (indices,) = sample(True, 31, 25.0, random_clip_sampling=False)
        # Step 25 / 12: frame k is the nearest to k x 2.083 (halves up), read around the 31-frame loop.
        self.assertEqual(indices, [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23, 25, 27, 29, 0])
        self.assertTrue((buffer > 0).all())                       # no black frame
        np.testing.assert_array_equal(indices, cyclic_clip_indices(31, FPC, 25 / 12))
        # black: the same first 15 frames, then one black frame (-1); the loop step equals every other step.
        _, (black,) = VideoDataset(data_paths=[], frames_per_clip=FPC, fps=12, frame_step=None,
                                   fractional_frame_step=True, random_clip_sampling=False)._sample_from_vr(
            Reader(31, 25.0), FPC)
        self.assertEqual(black.tolist(), indices[:15] + [-1])
        for n, native in ((7, 30.0), (12, 25.0), (40, 50.0), (1, 25.0)):
            for seed in range(3):
                with self.subTest(n=n, fps=native, seed=seed):
                    buffer, (idx,) = sample(True, n, native, seed=seed)
                    self.assertTrue(all(0 <= i < n for i in idx))
                    self.assertTrue((buffer > 0).all())

    def test_long_videos_are_read_as_without_padding(self):
        for random in (False, True):
            _, cycle = sample(True, 400, 25.0, seed=3, random_clip_sampling=random)
            ds = VideoDataset(data_paths=[], frames_per_clip=FPC, fps=12, frame_step=None, fractional_frame_step=True,
                              random_clip_sampling=random)
            np.random.seed(3)
            _, black = ds._sample_from_vr(Reader(400, 25.0), FPC)
            self.assertEqual(cycle, [b.tolist() for b in black])

    def test_the_monitor_and_probe_loaders_accept_it(self):
        loader = make_clip_loader(FPC, fps=12, fractional_frame_step=True, temporal_padding="cycle",
                                  random_clip_sampling=False)          # the study probe's clip loader
        _, (idx,) = loader._sample_from_vr(Reader(31, 25.0), FPC)
        self.assertEqual(idx.tolist()[-1], 0)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = os.path.join(tmp, "monitor_clips.csv")
            with open(manifest, "w") as f:
                f.write("a.mp4 0\n")
            monitor = MonitorClips(manifest=manifest, indices=[0], frames=FPC, fps=12, crop_size=32,
                                   temporal_padding="cycle", fractional_frame_step=True)
            self.assertTrue(monitor.videos.fractional_frame_step)
            self.assertEqual(monitor.videos.temporal_padding, "cycle")
            _, (idx,) = monitor.videos._sample_from_vr(Reader(31, 25.0), FPC)
            self.assertNotIn(-1, idx.tolist())

    def test_the_resume_record_does_not_involve_the_padding(self):
        v2 = fs.sampling_record(8, False)
        self.assertEqual(set(v2), {"fps", "fractional_frame_step"})
        fs.check_resume({fs.CHECKPOINT_KEY: v2}, fs.sampling_record(8, False))   # a v2 checkpoint resumes as before
        fs.check_resume({}, fs.sampling_record(8, False))
        with self.assertRaises(ValueError):
            fs.check_resume({fs.CHECKPOINT_KEY: v2}, fs.sampling_record(12, True))


if __name__ == "__main__":
    unittest.main()
