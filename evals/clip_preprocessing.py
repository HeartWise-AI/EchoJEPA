# evals/clip_preprocessing.py

"""The two clip-preprocessing options an encoder may have been pretrained with, for every evaluation path that
feeds clips to a frozen encoder (frozen probes, the study probe, the RADAR token cache), so that the probe or cache
reads clips as the encoder saw them in pretraining.

- `temporal_padding`: "black" (default), "loop" or "cycle", how a clip is filled when its video is too short
  (`src.datasets.video_dataset.VideoDataset`).
- `square`: null (default), "pad" (true means pad) or "resize", how a frame is made square before any crop or resize
  (`src.datasets.utils.video.transforms.square_frames`).

Both are read from the section that holds the other clip settings (`experiment.data` of a probe, `data` of a token
cache config). Records written before these options existed carry neither key: they read as the defaults, which is
what those runs used.
"""

from src.datasets.utils.video.transforms import resolve_square_mode
from src.datasets.video_dataset import validate_temporal_padding

DEFAULTS = {"temporal_padding": "black", "square": None}
KEYS = tuple(DEFAULTS)


def read(section):
    """{temporal_padding, square} of a config or record section (a mapping, or None), validated and normalized
    (`square: true` -> "pad", `false` -> None); a missing key is its default. A misspelt value raises."""
    section = section or {}
    padding = section.get("temporal_padding", DEFAULTS["temporal_padding"])
    return {"temporal_padding": validate_temporal_padding(padding),
            "square": resolve_square_mode(section.get("square", DEFAULTS["square"]))}


def non_default(settings):
    """The keys of `settings` that differ from the defaults. Fingerprints hold only these, so the fingerprint of a
    run on the defaults is the one it had before the options existed (old probes still resume and test)."""
    return {k: settings[k] for k in KEYS if settings[k] != DEFAULTS[k]}


def describe(settings):
    return ", ".join(f"{k}={settings[k]!r}" for k in KEYS)


def check_same(recorded, current, what, fix):
    """Refuse to score with other preprocessing than `recorded` (a record section, missing keys = defaults) holds.
    `what` names the trained thing (a probe, a cache) and `fix` says which config keys to set."""
    recorded, current = read(recorded), read(current)
    if recorded != current:
        raise ValueError(f"{what} was made with clip preprocessing {describe(recorded)}, but this run would read "
                         f"clips with {describe(current)}: set {fix} to the recorded values.")
    return recorded
