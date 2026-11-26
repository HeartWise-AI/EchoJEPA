"""Square frames before the crop (`square_frames`, `square` in app/vjepa_2_1/transforms.py and
evals/video_classification_frozen/utils.py): pad geometry, resize, and the default left unchanged."""
import numpy as np
import pytest
import torch

import src.datasets.utils.video.transforms as video_transforms
from app.vjepa_2_1.transforms import make_transforms as make_pretrain_transforms
from evals.video_classification_frozen.utils import make_transforms as make_eval_transforms
from src.datasets.utils.video.transforms import resolve_square_mode, square_frames

H, W = 30, 44  # a wide frame, about the 1.44:1 of an echo clip


def wide_clip(t=4, h=H, w=W):
    """uint8 [T, H, W, 3], never black, with distinct values in the first and last 3 columns."""
    clip = np.full((t, h, w, 3), 100, np.uint8)
    clip[:, :, :3] = 200
    clip[:, :, -3:] = 50
    return clip


def test_mode_values():
    assert resolve_square_mode(None) is None and resolve_square_mode(False) is None
    assert resolve_square_mode(True) == "pad"
    assert resolve_square_mode("pad") == "pad" and resolve_square_mode("resize") == "resize"
    for bad in ("Pad", "crop", 1, ""):
        with pytest.raises(ValueError):
            resolve_square_mode(bad)


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize("h,w", [(H, W), (W, H), (31, 44)])
def test_pad_geometry(as_tensor, h, w):
    clip = wide_clip(h=h, w=w)
    x = torch.from_numpy(clip) if as_tensor else clip
    out = square_frames(x, "pad")
    assert type(out) is type(x) and out.dtype == x.dtype
    out = np.asarray(out)
    side = max(h, w)
    assert out.shape == (4, side, side, 3)
    top, left = (side - h) // 2, (side - w) // 2
    assert np.array_equal(out[:, top:top + h, left:left + w], clip)        # the frame, centred, untouched
    mask = np.ones((side, side), bool)
    mask[top:top + h, left:left + w] = False
    assert out[:, mask].max() == 0                                         # everything else is black
    assert abs((side - h - top) - top) <= 1 and abs((side - w - left) - left) <= 1


def test_resize_fills_the_square():
    clip = wide_clip()
    out = square_frames(clip, "resize")
    assert out.shape == (4, W, W, 3) and out.dtype == np.uint8 and out.min() > 0
    assert (out[:, :, 0] == 200).all() and (out[:, :, -1] == 50).all()    # width unchanged, height stretched
    f = torch.from_numpy(clip).float()
    assert square_frames(f, "resize").dtype == torch.float32


def test_off_and_square_input_are_unchanged():
    clip = wide_clip()
    assert square_frames(clip, None) is clip
    sq = wide_clip(h=W, w=W)
    assert square_frames(sq, "pad") is sq


def run_pretrain(square, seed=0):
    t = make_pretrain_transforms(random_horizontal_flip=False, random_resize_aspect_ratio=(1.0, 1.0),
                                 random_resize_scale=(1.0, 1.0), crop_size=16, square=square)
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    return t(wide_clip())


def test_pretrain_default_unchanged():
    # Same seed, same output with the option off as with no option at all.
    t_old = make_pretrain_transforms(random_horizontal_flip=False, random_resize_aspect_ratio=(0.9, 1.1),
                                     random_resize_scale=(0.5, 1.0), crop_size=16)
    t_new = make_pretrain_transforms(random_horizontal_flip=False, random_resize_aspect_ratio=(0.9, 1.1),
                                     random_resize_scale=(0.5, 1.0), crop_size=16, square=None)
    import random
    for seed in range(5):
        random.seed(seed)
        a = t_old(wide_clip())
        random.seed(seed)
        b = t_new(wide_clip())
        assert torch.equal(a, b)


def test_pretrain_crop_keeps_the_sides_only_when_square():
    # A full-area square crop: without squaring it cannot fit a wide frame and falls back to a central crop of the
    # frame height, losing both side columns; padded to a square it keeps the whole width.
    norm = make_pretrain_transforms(crop_size=16)
    mean, std = norm.mean[0].item(), norm.std[0].item()
    side_value = lambda v: (v - mean) / std                                 # noqa: E731
    off = run_pretrain(None)
    pad = run_pretrain("pad")
    res = run_pretrain("resize")
    assert off.shape == pad.shape == res.shape == (3, 4, 16, 16)
    assert not torch.isclose(off[0, :, 8, 0], torch.tensor(side_value(200.0))).any()
    assert torch.isclose(pad[0, :, 8, 0], torch.tensor(side_value(200.0)), atol=0.2).all()
    assert torch.isclose(pad[0, :, 0, 8], torch.tensor(side_value(0.0))).all()     # black band on top
    assert torch.isclose(res[0, :, 0, 8], torch.tensor(side_value(100.0)), atol=0.05).all()  # no band


@pytest.mark.parametrize("views", [1, 2])
def test_eval_transform_square(views):
    # Marks 3 columns wide, 8 columns in from each side, like a sector that does not reach the frame edge.
    clip = np.full((4, 60, 88, 3), 100, np.uint8)
    clip[:, :, 8:11] = 200
    clip[:, :, 77:80] = 50
    off = make_eval_transforms(training=False, crop_size=32, num_views_per_clip=views)(clip)
    pad = make_eval_transforms(training=False, crop_size=32, num_views_per_clip=views, square="pad")(clip)
    assert len(off) == len(pad) == views
    assert pad[0].shape == off[0].shape == (3, 4, 32, 32)
    # With padding the whole width (both marked columns) survives the resize and centre crop.
    col = pad[0][0, 0, 16]
    assert col.max() > col[16] + 0.5 and col.min() < col[16] - 0.2
    if views == 1:
        col_off = off[0][0, 0, 16]
        assert (col_off - col_off[16]).abs().max() < 1e-4          # today: the sides are cut away


def test_eval_training_transform_accepts_square():
    t = make_eval_transforms(training=True, crop_size=16, square="pad", random_resize_scale=(1.0, 1.0),
                             random_resize_aspect_ratio=(1.0, 1.0))
    out = t(wide_clip())
    assert out[0].shape == (3, 4, 16, 16)
