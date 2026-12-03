"""Stills in pretraining as static clips (`VideoDataset.get_item_image`, `data.stills`): a still is one frame
repeated to the clip length; transforming the single frame then repeating it equals transforming the repeated
clip; a batch mixing stills and video clips collates with the trainer's mask collator; and a scratch model built
with the trainer's mask-token count (`len(mask) x len(dataset_fpcs)`, here 2 manifests) runs forward and backward
with the predictor using only mask token 0, so the extra tokens change no shape."""
import logging
import os
import random
import shutil
import tempfile
import unittest

import numpy as np
import torch

from app.vjepa_2_1.transforms import make_transforms
from app.vjepa_2_1.utils import init_video_model, token_validity
from src.datasets.video_dataset import VideoDataset
from src.masks.multiseq_multiblock3d import MaskCollator

PNG = ".png"
MP4 = ".mp4"  # built, not literal
CROP, FPC, TUBELET, PATCH = 64, 4, 2, 16
# The two mask configurations of the v2 configs.
MASKS = [
    {"aspect_ratio": [0.75, 1.5], "full_complement": False, "max_keep": None, "max_temporal_keep": 1.0,
     "num_blocks": 8, "spatial_scale": [0.15, 0.15], "temporal_scale": [1.0, 1.0]},
    {"aspect_ratio": [0.75, 1.5], "full_complement": False, "max_keep": None, "max_temporal_keep": 1.0,
     "num_blocks": 2, "spatial_scale": [0.7, 0.7], "temporal_scale": [1.0, 1.0]},
]


def transform():
    return make_transforms(random_horizontal_flip=False, random_resize_aspect_ratio=(0.9, 1.1),
                           random_resize_scale=(0.5, 1.0), crop_size=CROP, square="resize")


def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class StillFiles(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import cv2

        logging.disable(logging.INFO)
        cls.root = tempfile.mkdtemp(prefix="stills_pretraining_")
        rng = np.random.default_rng(0)
        cls.image = rng.integers(0, 255, (30, 44, 3), dtype=np.uint8)  # wide, like an echo screen
        cls.png = os.path.join(cls.root, "2022", "1", "st", f"a{PNG}")
        os.makedirs(os.path.dirname(cls.png))
        cv2.imwrite(cls.png, cls.image[..., ::-1])  # stored BGR -> read back RGB
        cls.stills_csv = os.path.join(cls.root, "stills.csv")
        with open(cls.stills_csv, "w") as f:
            f.write(f"{cls.png} 0\n")
        cls.video_csv = os.path.join(cls.root, "train.csv")
        with open(cls.video_csv, "w") as f:
            f.write(f"{os.path.join(cls.root, '2022', '1', 'st', 'clip' + MP4)} 0\n")

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)
        shutil.rmtree(cls.root, ignore_errors=True)

    def dataset(self, paths, **kw):
        return VideoDataset(data_paths=paths, dataset_fpcs=[FPC] * len(paths), fps=8, frame_step=None, transform=transform(),
                            datasets_weights=kw.pop("weights", None), **kw)


class TestStillAsStaticClip(StillFiles):

    def test_single_frame_transform_equals_the_repeated_clip_transform(self):
        frame = torch.from_numpy(self.image)[None]  # [1, H, W, 3]
        for s in range(5):
            with self.subTest(seed=s):
                seed(s)
                whole = transform()(frame.repeat(FPC, 1, 1, 1))
                seed(s)
                single = transform()(frame).repeat(1, FPC, 1, 1)
                self.assertEqual(tuple(whole.shape), (3, FPC, CROP, CROP))
                torch.testing.assert_close(single, whole)

    def test_a_still_is_a_static_clip_of_real_frames(self):
        ds = self.dataset([self.stills_csv])
        seed(0)
        buffer, label, clip_indices = ds[0]
        self.assertEqual(len(buffer), 1)
        clip = buffer[0]
        self.assertEqual(tuple(clip.shape), (3, FPC, CROP, CROP))
        for t in range(1, FPC):
            torch.testing.assert_close(clip[:, t], clip[:, 0])
        self.assertEqual(clip_indices[0].dtype, np.int64)
        self.assertTrue((clip_indices[0] == 0).all())
        # Every tubelet is a loss target (no -1 padding).
        v = token_validity(torch.from_numpy(clip_indices[0])[None], TUBELET, CROP // PATCH)
        self.assertTrue(bool(v.all()))
        # Same pixels as transforming the repeated clip with the same random draws.
        seed(0)
        expected = transform()(torch.from_numpy(self.image)[None].repeat(FPC, 1, 1, 1))
        torch.testing.assert_close(clip, expected)

    def test_without_transform_the_raw_repeated_frames_are_returned(self):
        ds = VideoDataset(data_paths=[self.stills_csv], dataset_fpcs=[FPC], fps=8, frame_step=None)
        buffer, _, clip_indices = ds[0]
        self.assertEqual(tuple(buffer.shape), (FPC, 30, 44, 3))
        np.testing.assert_array_equal(buffer[2].numpy(), self.image)


class TestMixedBatchAndModel(StillFiles):

    def mixed_batch(self):
        ds = self.dataset([self.video_csv, self.stills_csv], weights=[0.9, 0.1])
        # A video stand-in: the loader's decoded buffer and clip indices, as `loadvideo_decord` returns them.
        ds.loadvideo_decord = lambda uri, fpc: (np.full((fpc, 30, 44, 3), 77, np.uint8), [np.arange(fpc)])
        seed(1)
        return ds, [ds[0], ds[1], ds[0], ds[1]]

    def test_weights_give_the_stills_their_share(self):
        ds, _ = self.mixed_batch()
        w = np.asarray(ds.sample_weights)
        self.assertAlmostEqual(w[1] / w.sum(), 0.1)

    def test_mixed_batch_collates_and_trains_with_the_trainer_token_count(self):
        _, batch = self.mixed_batch()
        dataset_fpcs = [FPC, FPC]  # video manifest + stills manifest
        collator = MaskCollator(cfgs_mask=MASKS, dataset_fpcs=dataset_fpcs, crop_size=CROP, patch_size=PATCH,
                                tubelet_size=TUBELET)
        sample = collator(batch)
        self.assertEqual(len(sample), 1)  # one clip length: one group
        udata, masks_enc, masks_pred = sample[0]
        self.assertEqual(len(masks_enc), len(MASKS))
        clips, clip_indices = udata[0][0], udata[-1][0]
        self.assertEqual(tuple(clips.shape), (4, 3, FPC, CROP, CROP))
        self.assertEqual(clip_indices.dtype, torch.int64)
        self.assertTrue(bool(token_validity(clip_indices, TUBELET, CROP // PATCH).all()))

        num_mask_tokens = len(MASKS) * len(dataset_fpcs)  # app/vjepa_2_1/train.py
        self.assertEqual(num_mask_tokens, 4)
        torch.manual_seed(0)
        encoder, predictor = init_video_model(
            torch.device("cpu"), model_name="vit_tiny", crop_size=CROP, max_num_frames=FPC, tubelet_size=TUBELET,
            pred_depth=4, pred_embed_dim=96, use_rope=True, use_mask_tokens=True, num_mask_tokens=num_mask_tokens,
            zero_init_mask_tokens=True, return_all_tokens=True, n_output_distillation=4, modality_embedding=True,
            img_temporal_dim_size=1, interpolate_rope=True, uniform_power=True)
        z = encoder([clips], [masks_enc], training_mode=True)
        z_pred, z_context = predictor(z, [masks_enc], [masks_pred], mod="video")
        n_tokens = (FPC // TUBELET) * (CROP // PATCH) ** 2
        for m, (zp, mp) in enumerate(zip(z_pred[0], masks_pred)):
            with self.subTest(mask=m):
                self.assertEqual(tuple(zp.shape[:2]), tuple(mp.shape))
                self.assertLessEqual(int(mp.max()), n_tokens - 1)
        loss = sum(zp.float().pow(2).mean() for zp in z_pred[0])
        loss.backward()
        tokens = predictor.backbone.mask_tokens
        self.assertEqual(len(tokens), 4)
        # One clip length: every mask of the batch uses token 0; the other three never get a gradient, so they
        # change nothing for a scratch run (they only make the checkpoint's predictor differ from a
        # one-manifest config).
        self.assertIsNotNone(tokens[0].grad)
        self.assertGreater(float(tokens[0].grad.abs().sum()), 0.0)
        for i in (1, 2, 3):
            self.assertTrue(tokens[i].grad is None or float(tokens[i].grad.abs().sum()) == 0.0)


if __name__ == "__main__":
    unittest.main()
