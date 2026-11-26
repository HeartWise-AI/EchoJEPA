# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


def _make_transforms(crop_size=256, square=None):
    from ..video_classification_frozen.utils import make_transforms

    return make_transforms(crop_size=crop_size, training=False, square=square)


def vjepa2_preprocessor(*, pretrained: bool = True, **kwargs):
    """The evaluation transform. `square` (default None: off) makes frames square first, "pad" or "resize", as an
    encoder pretrained with `data_aug.square` saw them. Temporal padding is the clip loader's, not this transform's."""
    crop_size = kwargs.get("crop_size", 256)
    return _make_transforms(crop_size=crop_size, square=kwargs.get("square"))
