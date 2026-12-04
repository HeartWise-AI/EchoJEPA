# src/datasets/utils/clip_conditioning.py

"""View, acquisition and clip-kind ids for the predictor-only conditioning of pretraining
(`model.predictor_conditioning`).

Encoder v3 can give the PREDICTOR of V-JEPA 2.1 three learned embeddings per sample: the clip's view, its
acquisition mode and its kind (a video clip or a still). The encoder (context and EMA target) never sees them, so an
encoder checkpoint of a conditioned run is used downstream exactly like one of an unconditioned run. The option is
off by default; without it nothing here is used.

Vocabularies (fixed in code, versioned by `VERSION`; a checkpoint and the run record keep them, so an id cannot
silently change meaning between runs, a resume or a cooldown):

- views: the 20 classes the retrained view classifier s5 is deployed at (the old 20-view classifier's classes, the
  same names as `app/radar/ontology.py` `VIEWS`). Every other class name maps to its parent through
  `evals/view_classifier/classes.py`, the one definition of the view classes in the repository: `PARENT` (the PSAX
  levels and PLAX_ZOOM_AV) and `FORM_EXTRAS` (A4C_RV, PLAX_ZOOM_MV, RVOT, AORTA_ASC, SUBCOSTAL_4C, SUBCOSTAL_IVC).
  `OTHER` is a view the classifier gave; a clip without a view label is `unknown`.
- acquisitions: the categories of the acquisition index (docs/acquisition_index.md, `app/radar/ontology.py`
  `ACQUISITION_CATEGORIES`) without `unknown`: bmode, color_flow, spectral_doppler, mmode, other.
- kinds: `video` or `still` (an image row, read as a static clip), from the row's file extension, as `VideoDataset`
  picks its reader.

Each vocabulary has one more id, the last: `unknown`, for a sample without a label and for the ids dropped in
training (`unknown_prob`).

The view and acquisition labels come from a table written by `data/retrain_conditioning.py`: a CSV with the columns
`path` (the first field of a training manifest row, written exactly as in the manifest), `view` and `acquisition`
(names of the vocabularies, or empty / `unknown`). A training row missing from the table gets `unknown` for both; a
manifest none of whose rows is in the table, and a manifest of video rows none of which has a known view, are
refused (the paths are then written differently). Messages give counts and class names, never paths.
"""

import hashlib
import math
import os

import numpy as np
import torch

from evals.view_classifier import classes as view_classes

VERSION = "views20_acq5_kinds2_v2"
UNKNOWN = "unknown"

# The s5 view classifier's classes merged to their 20 parent classes (= app/radar/ontology.py VIEWS, same order).
VIEWS = (
    "A2C", "A2C_LV", "A2C_ZOOM", "A3C", "A3C_LV", "A3C_ZOOM", "A4C", "A4C_LV", "A4C_ZOOM", "A5C", "A5C_ZOOM",
    "PLAX", "PLAX_DEEP", "PLAX_ZOOM", "PSAX", "PSAX_AV", "RVINF", "SUBCOSTAL", "SUPRASTERNAL", "OTHER",
)
# Class names that are not parent classes -> their parent, from evals/view_classifier/classes.py (not a second copy).
VIEW_PARENTS = {**{c: p for c, p in view_classes.PARENT.items() if c != p}, **view_classes.FORM_EXTRAS}
ACQUISITIONS = ("bmode", "color_flow", "spectral_doppler", "mmode", "other")
KINDS = ("video", "still")
# Read as `unknown`: empty cells, and the label `data/retrain_manifests.py --allow-missing-views` gives a clip
# without a view.
MISSING_NAMES = ("", UNKNOWN, "<missing>", "nan", "None")

NUM_VIEWS, NUM_ACQUISITIONS, NUM_KINDS = len(VIEWS), len(ACQUISITIONS), len(KINDS)
UNKNOWN_VIEW, UNKNOWN_ACQUISITION, UNKNOWN_KIND = NUM_VIEWS, NUM_ACQUISITIONS, NUM_KINDS
# The ids of a sample, in this order: [view, acquisition, kind].
UNKNOWN_IDS = (UNKNOWN_VIEW, UNKNOWN_ACQUISITION, UNKNOWN_KIND)

# Checkpoints of a conditioned run hold `vocabulary_record(...)` and the labels table's sha256 under this key; a run
# without the option writes no such key.
CHECKPOINT_KEY = "predictor_conditioning"
CONFIG_KEYS = ("labels", "unknown_prob", "accept_new_labels")
LABEL_COLUMNS = ("path", "view", "acquisition")
DEFAULT_UNKNOWN_PROB = 0.3


class ConditioningError(ValueError):
    """The conditioning config, its labels table or a checkpoint's vocabulary is not usable."""


def view_id(name):
    """The id of a view name (a parent class, or an s5 class / label name with a parent); `unknown` for a missing
    label. Raises `ConditioningError` for any other name."""
    name = "" if name is None else str(name).strip()
    if name in MISSING_NAMES:
        return UNKNOWN_VIEW
    if name in VIEWS:
        return VIEWS.index(name)
    if name in VIEW_PARENTS:
        return VIEWS.index(VIEW_PARENTS[name])
    raise ConditioningError(f"View {name!r} is not in the conditioning vocabulary {VERSION}.")


def kind_id(path):
    """`still` for an image row (the extensions `VideoDataset` reads as an image), else `video`."""
    from src.datasets.utils.stills_check import is_image_path

    return KINDS.index("still" if is_image_path(str(path)) else "video")


def acquisition_id(name):
    """The id of an acquisition category; `unknown` for a missing label. Raises for any other name."""
    name = "" if name is None else str(name).strip()
    if name in MISSING_NAMES:
        return UNKNOWN_ACQUISITION
    if name in ACQUISITIONS:
        return ACQUISITIONS.index(name)
    raise ConditioningError(f"Acquisition {name!r} is not in the conditioning vocabulary {VERSION}.")


def from_config(cfg):
    """`model.predictor_conditioning` validated: None when absent or null (off), else
    {"labels": path, "unknown_prob": float, "accept_new_labels": bool}. Anything else (`{}`, `false`, ...) is
    refused, never read as on or off. `accept_new_labels: true` lets a resume or a cooldown use a labels table with
    another checksum than its checkpoint's (a rebuilt table)."""
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        raise ConditioningError("model.predictor_conditioning must be a mapping {labels, unknown_prob} or null.")
    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:
        raise ConditioningError(f"model.predictor_conditioning: unknown keys {unknown}.")
    labels = cfg.get("labels")
    if not isinstance(labels, str) or not labels:
        raise ConditioningError("model.predictor_conditioning.labels must be the path of the labels table.")
    if labels.startswith("/your_"):
        raise ConditioningError(f"model.predictor_conditioning.labels is still a placeholder: {labels!r}.")
    p = cfg.get("unknown_prob", DEFAULT_UNKNOWN_PROB)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p < 1:
        raise ConditioningError(f"model.predictor_conditioning.unknown_prob must be in [0, 1), got {p!r}.")
    accept = cfg.get("accept_new_labels", False)
    if not isinstance(accept, bool):
        raise ConditioningError("model.predictor_conditioning.accept_new_labels must be true or false.")
    return {"labels": labels, "unknown_prob": float(p), "accept_new_labels": accept}


def vocabulary_record(unknown_prob):
    """What a conditioned checkpoint and run record keep: the vocabularies in id order (the last id is `unknown`)
    and the training drop probability."""
    return {"version": VERSION, "views": [*VIEWS, UNKNOWN], "acquisitions": [*ACQUISITIONS, UNKNOWN],
            "kinds": [*KINDS, UNKNOWN], "unknown_prob": float(unknown_prob)}


def checkpoint_record(cfg):
    """What a conditioned run saves in its checkpoints (`cfg` from `from_config`): `vocabulary_record` and the
    labels table's sha256."""
    return {**vocabulary_record(cfg["unknown_prob"]), "labels_sha256": _sha256(cfg["labels"])}


def check_resume(checkpoint, current, path="the checkpoint", accept_new_labels=False):
    """Refuse to resume, or to cool down from, `checkpoint` (a dict) when its predictor conditioning differs from
    this run's: `current` is `checkpoint_record(...)`, or None when the option is off. A checkpoint without the key
    was trained without conditioning. A labels table with another sha256 is refused too, unless
    `accept_new_labels` (`model.predictor_conditioning.accept_new_labels: true`): a rebuilt table can be
    legitimate, but it changes what the ids of some rows mean."""
    saved = checkpoint.get(CHECKPOINT_KEY)
    if saved == current:
        return
    if saved is not None and current is not None:
        rest = lambda r: {k: v for k, v in r.items() if k != "labels_sha256"}  # noqa: E731
        if rest(saved) == rest(current):
            if accept_new_labels:
                return
            raise ConditioningError(
                f"{path} was trained with a conditioning labels table of sha256 {str(saved.get('labels_sha256'))[:12]} "
                f"and this run reads one of sha256 {str(current.get('labels_sha256'))[:12]}. If the table was rebuilt "
                "on purpose, set model.predictor_conditioning.accept_new_labels: true.")
    if saved is None:
        raise ConditioningError(
            f"{path} was trained without model.predictor_conditioning and this run asks for it. A resume or a "
            "cooldown keeps the setting of its run; start a new run from its weights instead (meta.init_checkpoint "
            "with meta.init_predictor_conditioning_fresh: true).")
    if current is None:
        raise ConditioningError(
            f"{path} was trained with model.predictor_conditioning ({saved.get('version')}) and this run has it "
            "off. A resume or a cooldown keeps the setting of its run.")
    raise ConditioningError(
        f"{path} was trained with predictor conditioning {saved} and this run asks for {current}. A resume or a "
        "cooldown keeps the vocabularies and the drop probability of its run.")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def names_to_ids(values, to_id, what):
    """Vectorised `to_id` over a column (one call per distinct name); unknown names are listed with counts."""
    import pandas as pd

    values = pd.Series(values, dtype=object).fillna("").astype(str).str.strip()
    counts = values.value_counts()
    mapping, bad = {}, []
    for name, n in counts.items():
        try:
            mapping[name] = to_id(name)
        except ConditioningError:
            bad.append(f"{name} ({int(n)})")
    if bad:
        raise ConditioningError(f"{what.capitalize()} names outside the vocabulary {VERSION}: "
                                f"{', '.join(sorted(bad))}.")
    return values.map(mapping).to_numpy(dtype=np.int16)


def load_labels(path):
    """The labels table as (paths: pandas Index, ids: int16 [N, 2] (view, acquisition), sha256). Refuses missing
    columns, a path listed twice and names outside the vocabularies."""
    import pandas as pd

    if not os.path.isfile(path):
        raise ConditioningError("model.predictor_conditioning.labels names no readable file.")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in LABEL_COLUMNS if c not in table.columns]
    if missing:
        raise ConditioningError(f"The labels table has no columns {missing} (needs {list(LABEL_COLUMNS)}).")
    paths = pd.Index(table["path"].astype(str))
    if paths.has_duplicates:
        raise ConditioningError(f"The labels table lists {int(paths.duplicated().sum())} paths twice.")
    ids = np.stack([names_to_ids(table["view"], view_id, "view"),
                    names_to_ids(table["acquisition"], acquisition_id, "acquisition")],
                   axis=1)
    return paths, ids, _sha256(path)


def label_samples(samples, num_samples_per_dataset, labels_path):
    """(ids int16 [len(samples), 3], summary) for the rows of a `VideoDataset`: each row's (view, acquisition) id
    from the labels table (`unknown` for a row the table lacks) and its kind (from its extension). `summary` (counts
    only, per manifest in `datasets` order) goes to the run folder.

    Refused: a manifest with no row in the table, and a manifest holding video rows none of which has a known view
    (the table's paths, or those of the view labels it was built from, are written differently). A manifest of
    stills only may have no view (the view classifier labels clips, not stills): it is not refused for that; its
    known-acquisition count is in the summary and the log."""
    paths, table_ids, digest = load_labels(labels_path)
    position = paths.get_indexer([str(s) for s in samples])
    found = position >= 0
    ids = np.tile(np.asarray(UNKNOWN_IDS, dtype=np.int16), (len(samples), 1))
    ids[found, :2] = table_ids[position[found]]
    ids[:, 2] = [kind_id(s) for s in samples]
    summary, start = [], 0
    for i, n in enumerate(num_samples_per_dataset):
        part, hit = ids[start:start + n], found[start:start + n]
        entry = {"manifest_index": i, "rows": int(n), "labelled": int(hit.sum()),
                 "view_known": int((part[:, 0] != UNKNOWN_VIEW).sum()),
                 "acquisition_known": int((part[:, 1] != UNKNOWN_ACQUISITION).sum()),
                 "stills": int((part[:, 2] == KINDS.index("still")).sum()),
                 "views": {name: int((part[:, 0] == k).sum()) for k, name in enumerate([*VIEWS, UNKNOWN])},
                 "acquisitions": {name: int((part[:, 1] == k).sum())
                                  for k, name in enumerate([*ACQUISITIONS, UNKNOWN])}}
        entry["views"] = {k: v for k, v in entry["views"].items() if v}
        entry["acquisitions"] = {k: v for k, v in entry["acquisitions"].items() if v}
        summary.append(entry)
        start += n
    empty = [e["manifest_index"] for e in summary if e["rows"] and not e["labelled"]]
    if empty:
        raise ConditioningError(f"The labels table names no row of the manifests {empty} (datasets order): their "
                                "paths are probably written differently from the table's.")
    no_view = [e["manifest_index"] for e in summary if e["rows"] > e["stills"] and not e["view_known"]]
    if no_view:
        raise ConditioningError(f"No video row of the manifests {no_view} (datasets order) has a known view in the "
                                "labels table: the view labels it was built from probably name the clips differently.")
    return ids, {"version": VERSION, "labels_sha256": digest, "labels_rows": int(len(paths)), "manifests": summary}


def drop_to_unknown(ids, prob, generator=None):
    """Training dropout of the ids: each id of each sample (`ids` long [B, 3]: view, acquisition, kind) is
    replaced by its `unknown` id with probability `prob`, independently. `generator`: the run's own (seeded per
    rank), so the drops of the ranks are not the same."""
    if prob <= 0:
        return ids
    drop = torch.rand(ids.shape, device=ids.device, generator=generator) < prob
    unknown = torch.as_tensor(UNKNOWN_IDS, dtype=ids.dtype, device=ids.device).expand_as(ids)
    return torch.where(drop, unknown, ids)


def run_record_entry(cfg):
    """What `run_record.jsonl` keeps about `model.predictor_conditioning`: None when off, else the vocabularies,
    the drop probability and the labels table's checksum. Never raises (the start-up checks raise instead)."""
    if not cfg or not isinstance(cfg, dict):
        return None
    p = cfg.get("unknown_prob", DEFAULT_UNKNOWN_PROB)
    entry = {**vocabulary_record(p if isinstance(p, (int, float)) and math.isfinite(p) else float("nan")),
             "labels": cfg.get("labels"), "accept_new_labels": cfg.get("accept_new_labels", False)}
    try:
        entry["labels_sha256"] = _sha256(cfg.get("labels"))
    except Exception as e:  # recorded, not raised: the start-up check reports the problem.
        entry["error"] = type(e).__name__
    return entry
