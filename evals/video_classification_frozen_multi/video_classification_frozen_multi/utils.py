# evals/video_classification_frozen_multi/utils.py

"""The clip transforms of the multi-clip probe: the single-clip probe's (`evals/video_classification_frozen/utils.py`),
re-exported rather than copied, so both read clips the same way, including the `square` option."""

from evals.video_classification_frozen.utils import (  # noqa: F401
    EvalVideoTransform,
    VideoTransform,
    make_transforms,
    tensor_normalize,
)
