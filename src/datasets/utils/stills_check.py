# src/datasets/utils/stills_check.py

"""Checks for de-identified Doppler/measurement stills in a pretraining manifest.

`data/retrain_stills.py build` writes a stills folder (outside the repository):

- `stills.csv`: one `<png_path> 0` row per kept still (the `VideoDataset` manifest format). `VideoDataset` reads
  an image row as one frame repeated to its manifest's clip length (`get_item_image`), so the encoder sees a still
  as a static clip: as long as the video clips (v2), or, with `data.stills.frames` set to `data.tubelet_size`, a
  2-frame clip of one tubelet, a single temporal token (v3). No frame rate applies to a still;
- `stills_kept.parquet`: one row per kept still (still_id, png_path, patient_id, study_id, year, manufacturer,
  archive_split, ...);
- `flagged_ids.csv`: every still id an OCR PHI sample flagged (any status other than clean), all removed;
- `MANIFEST.json`: inputs and their sha256, the vendor allow-list, the rules, counts and the outputs' sha256.

`verify_stills_dir` re-checks a folder from its files: the outputs still have their recorded sha256, every row
of `stills.csv` is a kept still, every kept still has an allowed manufacturer, a year at most the recorded
`max_year` (never 2025 or later), the archive train split, is not flagged, and belongs to no patient of the
recorded drop lists or of the exclusion list. The builder runs it before publishing a folder and the trainer
runs it at start (`check_training_stills`), so a stills manifest that holds an excluded vendor or patient cannot
be trained on. Messages hold counts only, never identifiers or paths of patients.

Vendors. A vendor is allowed only when the per-vendor PHI OCR check of the stills passed for it. Every other
vendor, including an empty manufacturer and any name the policy does not list as passed, is excluded. Vendors with
zero flags but too few sampled stills to show a pass rate (`small_sample`) are excluded unless asked for.

The per-vendor results are private: they live in a JSON file outside the repository, named by the environment
variable `ECHOJEPA_STILLS_VENDOR_POLICY`, `{"passed": [...], "small_sample": [...], "failed": [...]}` (manufacturer
names as written in the still table). Without it every vendor check refuses, so no still can be built or trained on.
"""

import hashlib
import json
import math
import os

import pandas as pd

STAGE_VERSION = "retrain_stills_v1"
MANIFEST_FILE = "MANIFEST.json"
STILLS_CSV = "stills.csv"
KEPT_TABLE = "stills_kept.parquet"
FLAGGED_IDS = "flagged_ids.csv"
IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")  # what `VideoDataset.__getitem__` reads as an image.
# The temporal test year and later: never in pretraining.
FIRST_HELD_OUT_YEAR = 2025

# The private vendor policy (see the module docstring). Its lists:
# - passed: passed the per-vendor stills PHI OCR check (lower bound of the 95% interval above the 95% bar);
# - small_sample: no flagged still, but too few sampled stills for the interval to clear the bar: excluded by
#   default, allowed only when asked for explicitly (`--include-small-sample-vendors`);
# - failed: did not pass. Never allowed, whatever the arguments (listed so that a typo cannot add them).
VENDOR_POLICY_ENV = "ECHOJEPA_STILLS_VENDOR_POLICY"
VENDOR_POLICY_KEYS = ("passed", "small_sample", "failed")
# A config entry that was never filled in (the templates hold this in place of the private names).
VENDOR_PLACEHOLDER_PREFIX = "your_"


class StillsCheckError(ValueError):
    """A stills manifest, its folder or the `data.stills` config is not safe or not consistent."""


def load_vendor_policy(path=None):
    """The vendor policy from `path` (default: `$ECHOJEPA_STILLS_VENDOR_POLICY`) as
    {"passed", "small_sample", "failed": tuples of names, "sha256": the file's checksum}. Refuses a missing file, a
    malformed one, an empty `passed` list, a name in two lists and an empty name outside `failed`."""
    path = path or os.environ.get(VENDOR_POLICY_ENV)
    if not path:
        raise StillsCheckError(f"No vendor policy: set {VENDOR_POLICY_ENV} to the private vendor policy JSON "
                               "(the per-vendor results of the stills PHI OCR check).")
    if not os.path.isfile(path):
        raise StillsCheckError(f"The vendor policy {VENDOR_POLICY_ENV} names no readable file.")
    try:
        with open(path) as f:
            raw = json.load(f)
    except ValueError as e:
        raise StillsCheckError(f"The vendor policy is not valid JSON: {e}.") from None
    if not isinstance(raw, dict) or set(raw) != set(VENDOR_POLICY_KEYS):
        raise StillsCheckError(f"The vendor policy must be a JSON object with exactly the keys "
                               f"{list(VENDOR_POLICY_KEYS)}.")
    policy = {}
    for key in VENDOR_POLICY_KEYS:
        names = raw[key]
        if not isinstance(names, list) or not all(isinstance(v, str) for v in names):
            raise StillsCheckError(f"The vendor policy's {key!r} must be a list of manufacturer names.")
        if len(set(names)) != len(names):
            raise StillsCheckError(f"The vendor policy's {key!r} names a vendor twice.")
        policy[key] = tuple(names)
    if not policy["passed"]:
        raise StillsCheckError("The vendor policy lists no passed vendor.")
    if any(not v.strip() for v in policy["passed"] + policy["small_sample"]):
        raise StillsCheckError("The vendor policy allows an empty manufacturer: it can only be listed as failed.")
    listed = [v for key in VENDOR_POLICY_KEYS for v in policy[key]]
    if len(set(listed)) != len(listed):
        raise StillsCheckError("The vendor policy names a vendor in two lists.")
    policy["sha256"] = sha256_file(path)
    return policy


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def resolve_vendors(vendors=None, include_small_sample=False, policy=None):
    """The vendor allow-list: `vendors` (default: the policy's passed vendors), plus its small-sample vendors when
    asked. Refuses a failed vendor and any name the PHI check did not pass (an unknown name is excluded, not
    allowed). `policy` defaults to `load_vendor_policy()`."""
    policy = policy or load_vendor_policy()
    chosen = list(policy["passed"] if vendors is None else vendors)
    if include_small_sample:
        chosen += [v for v in policy["small_sample"] if v not in chosen]
    if not chosen:
        raise StillsCheckError("The vendor allow-list is empty.")
    failed = sorted({v for v in chosen if v.strip() in policy["failed"] or not v.strip()})
    if failed:
        raise StillsCheckError(f"Vendors {failed} did not pass the stills PHI check and are never allowed.")
    unknown = sorted(set(chosen) - set(policy["passed"]) - set(policy["small_sample"]))
    if unknown:
        raise StillsCheckError(f"Vendors {unknown} have no passed stills PHI check: they cannot be allowed.")
    if len(set(chosen)) != len(chosen):
        raise StillsCheckError("The vendor allow-list names a vendor twice.")
    return sorted(chosen)


def manifest_paths(manifest_csv):
    """The first field of every non-empty row of a `<path> <label>` manifest (`::` separator accepted)."""
    paths = []
    with open(manifest_csv) as f:
        for raw in f:
            line = raw.strip()
            if line:
                paths.append(line.split("::", 1)[0] if "::" in line else line.split(None, 1)[0])
    return paths


def is_image_path(path):
    return path.rsplit(".", 1)[-1].lower() in IMAGE_EXTENSIONS


def count_image_rows(manifest_csv):
    """(image rows, rows) of a manifest, by the extension `VideoDataset` uses to pick its image reader."""
    images = rows = 0
    with open(manifest_csv) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            path = line.split("::", 1)[0] if "::" in line else line.split(None, 1)[0]
            rows += 1
            images += is_image_path(path)
    return images, rows


def _normalize_patient(values):
    from src.datasets.utils.exclusion_check import normalize_patient

    return normalize_patient(values)


def load_manifest(stills_dir):
    path = os.path.join(stills_dir, MANIFEST_FILE)
    if not os.path.isfile(path):
        raise StillsCheckError(f"No {MANIFEST_FILE} beside the stills manifest: build it with data/retrain_stills.py.")
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("stage") != STAGE_VERSION:
        raise StillsCheckError(f"{MANIFEST_FILE} has stage {manifest.get('stage')!r}, expected {STAGE_VERSION!r}.")
    return manifest


def verify_stills_dir(manifest_csv, vendors=None, exclusion_csv=None):
    """Re-check a stills folder from its files (see the module docstring). `vendors`, when given (the training
    config's list), must equal the folder's allow-list. `exclusion_csv`, when given (the trainer's
    `data.exclusion_list`), must be the list the folder was built with (same sha256), and no kept patient may be on
    it. Returns a record of counts and checksums (no identifiers); raises `StillsCheckError` otherwise."""
    stills_dir = os.path.dirname(os.path.abspath(manifest_csv))
    if os.path.basename(manifest_csv) != STILLS_CSV:
        raise StillsCheckError(f"The stills manifest must be the folder's {STILLS_CSV}.")
    manifest = load_manifest(stills_dir)
    outputs = manifest.get("outputs") or {}
    problems = []
    digests = {}
    for name in (STILLS_CSV, KEPT_TABLE, FLAGGED_IDS):
        path = os.path.join(stills_dir, name)
        if not os.path.isfile(path):
            raise StillsCheckError(f"The stills folder has no {name}.")
        digests[name] = sha256_file(path)
        recorded = (outputs.get(name) or {}).get("sha256")
        if digests[name] != recorded:
            problems.append(f"{name} has sha256 {digests[name][:12]}, not the recorded {str(recorded)[:12]}")
    if problems:
        raise StillsCheckError("The stills folder changed after it was built: " + "; ".join(problems) + ".")

    vendor_policy = load_vendor_policy()
    allowed = resolve_vendors((manifest.get("vendors") or {}).get("allowed") or [], policy=vendor_policy)
    if vendors is not None and sorted(vendors) != allowed:
        raise StillsCheckError(f"data.stills.vendors {sorted(vendors)} differs from the vendors the stills manifest "
                               f"was built with {allowed}.")
    max_year = int((manifest.get("rules") or {}).get("max_year", FIRST_HELD_OUT_YEAR - 1))
    if max_year >= FIRST_HELD_OUT_YEAR:
        raise StillsCheckError(f"The stills manifest allows year {max_year}: {FIRST_HELD_OUT_YEAR} and later are held out.")
    splits = list((manifest.get("rules") or {}).get("splits") or [])
    if splits != ["train"]:
        raise StillsCheckError(f"The stills manifest was built from splits {splits}, not the train split only.")

    paths = manifest_paths(os.path.join(stills_dir, STILLS_CSV))
    kept = pd.read_parquet(os.path.join(stills_dir, KEPT_TABLE),
                           columns=["still_id", "png_path", "patient_id", "year", "manufacturer", "archive_split"])
    if len(set(paths)) != len(paths):
        problems.append(f"{len(paths) - len(set(paths))} repeated rows in {STILLS_CSV}")
    if set(paths) != set(kept.png_path) or len(kept) != len(paths):
        problems.append(f"{STILLS_CSV} ({len(paths)} rows) and {KEPT_TABLE} ({len(kept)} rows) list different stills")
    not_images = sum(not is_image_path(p) for p in paths)
    if not_images:
        problems.append(f"{not_images} rows are not images")
    bad_vendor = ~kept.manufacturer.fillna("").isin(allowed)
    if bad_vendor.any():
        problems.append(f"{int(bad_vendor.sum())} stills have a manufacturer outside the allow-list")
    years = pd.to_numeric(kept.year, errors="coerce")
    bad_year = years.isna() | (years > max_year)
    if bad_year.any():
        problems.append(f"{int(bad_year.sum())} stills are after {max_year} or have no year")
    bad_split = kept.archive_split.ne("train")
    if bad_split.any():
        problems.append(f"{int(bad_split.sum())} stills are not in the archive train split")
    patients = _normalize_patient(kept.patient_id)
    if patients.isna().any():
        problems.append(f"{int(patients.isna().sum())} stills have no patient")
    flagged = set(pd.read_csv(os.path.join(stills_dir, FLAGGED_IDS), dtype=str, keep_default_na=False).still_id)
    n_flagged = int(kept.still_id.isin(flagged).sum())
    if n_flagged:
        problems.append(f"{n_flagged} stills were flagged by an OCR PHI sample")
    if not flagged:
        problems.append(f"{FLAGGED_IDS} is empty: the flagged stills of the OCR samples were not given")

    drop_lists = {}
    for name, info in (manifest.get("drop_patients") or {}).items():
        path = info.get("path")
        if not path or not os.path.isfile(path):
            problems.append(f"drop list {name} is no longer readable")
            continue
        digest = sha256_file(path)
        if digest != info.get("sha256"):
            problems.append(f"drop list {name} changed since the build")
        ids = set(_normalize_patient(pd.read_csv(path, dtype=str, keep_default_na=False).patient_id).dropna())
        hit = int(patients.isin(ids).sum())
        if hit:
            problems.append(f"{hit} stills belong to patients of drop list {name}")
        drop_lists[name] = {"sha256": digest, "patients": len(ids)}

    exclusion = None
    if exclusion_csv:
        from src.datasets.utils.exclusion_check import load_excluded_patients

        excluded, digest, _ = load_excluded_patients(exclusion_csv)
        built_with = (manifest.get("inputs") or {}).get("exclusion", {}).get("sha256")
        if digest != built_with:
            problems.append(f"the exclusion list (sha256 {digest[:12]}) is not the one the stills manifest was built "
                            f"with ({str(built_with)[:12]})")
        hit = int(patients.isin(excluded).sum())
        if hit:
            problems.append(f"{hit} stills belong to excluded patients")
        exclusion = {"sha256": digest, "patients_listed": len(excluded)}
    if problems:
        raise StillsCheckError("Stills manifest check failed: " + "; ".join(problems) + ".")
    return {
        "stage": STAGE_VERSION,
        "manifest": os.path.join(stills_dir, STILLS_CSV),
        "manifest_json_sha256": sha256_file(os.path.join(stills_dir, MANIFEST_FILE)),
        "outputs_sha256": digests,
        "vendors_allowed": allowed,
        "vendor_policy_sha256": vendor_policy["sha256"],
        "max_year": max_year,
        "stills": len(kept),
        "patients": int(patients.nunique()),
        "by_vendor": {str(k): int(v) for k, v in kept.manufacturer.value_counts().sort_index().items()},
        "flagged_ids_listed": len(flagged),
        "drop_patients": drop_lists,
        "exclusion": exclusion,
    }


def check_stills_config(cfgs_data):
    """Validate `data.stills` against the rest of `data`. Returns None without a `stills` section, else
    {"index", "manifest", "share", "vendors", "frames"}.

    `stills: {manifest, share, vendors[, frames]}`: `manifest` must be one of `datasets` (exactly once);
    `datasets_weights` must be set and give it `share` of the samples (weight / sum of weights; `VideoDataset` spreads
    each manifest's weight evenly over its rows); `vendors` is the allow-list the stills manifest must have been built
    with. Without `frames` (v2), the stills' `dataset_fpcs` entry must be the longest clip length, so a still is a
    static clip as long as the video clips. `frames` names the stills' clip length explicitly and must equal their
    `dataset_fpcs` entry: either that longest length, or `data.tubelet_size` (default 2), a still as one tubelet
    (v3: a 1 x H x W token grid, masked in space only)."""
    stills = cfgs_data.get("stills")
    if stills is None:
        return None
    if not isinstance(stills, dict):
        raise StillsCheckError("data.stills must be a mapping {manifest, share, vendors[, frames]}.")
    unknown = set(stills) - {"manifest", "share", "vendors", "frames"}
    missing = {"manifest", "share", "vendors"} - set(stills)
    if unknown or missing:
        raise StillsCheckError(f"data.stills: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}.")
    manifest, share, vendors = stills["manifest"], stills["share"], stills["vendors"]
    if not isinstance(manifest, str) or manifest.startswith("/your_"):
        raise StillsCheckError(f"data.stills.manifest is still a placeholder or not a path: {manifest!r}.")
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 1:
        raise StillsCheckError(f"data.stills.share must be a number in (0, 1), got {share!r}.")
    if not isinstance(vendors, list) or not all(isinstance(v, str) for v in vendors):
        raise StillsCheckError("data.stills.vendors must be a list of manufacturer names.")
    if any(v.startswith(VENDOR_PLACEHOLDER_PREFIX) for v in vendors):
        raise StillsCheckError("data.stills.vendors is still a placeholder: list the passed vendors of the private "
                               f"vendor policy (${VENDOR_POLICY_ENV}).")
    resolve_vendors(vendors)
    datasets = list(cfgs_data.get("datasets") or [])
    if datasets.count(manifest) != 1:
        raise StillsCheckError("data.stills.manifest must be listed exactly once in data.datasets.")
    index = datasets.index(manifest)
    weights = cfgs_data.get("datasets_weights")
    if not weights or len(weights) != len(datasets):
        raise StillsCheckError("data.stills needs datasets_weights, one per manifest: the stills share is a weight.")
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not w >= 0 for w in weights):
        raise StillsCheckError("datasets_weights must be numbers >= 0.")
    total = float(sum(weights))
    effective = weights[index] / total if total > 0 else float("nan")
    if not math.isfinite(effective) or abs(effective - share) > 1e-6:
        raise StillsCheckError(f"datasets_weights give the stills manifest a share of {effective:.6f}, not "
                               f"data.stills.share {share}.")
    fpcs = list(cfgs_data.get("dataset_fpcs") or [])
    if len(fpcs) != len(datasets):
        raise StillsCheckError("dataset_fpcs needs one entry per manifest.")
    frames = stills.get("frames")
    if frames is None:
        if fpcs[index] != max(fpcs):
            raise StillsCheckError(f"The stills manifest has {fpcs[index]} frames per clip; it must have the longest "
                                   f"clip length ({max(fpcs)}), so that a still is a static clip as long as the "
                                   "videos (or set data.stills.frames to the tubelet size for one-tubelet stills).")
    else:
        tubelet = cfgs_data.get("tubelet_size", 2)
        if isinstance(frames, bool) or not isinstance(frames, int) or frames not in (tubelet, max(fpcs)):
            raise StillsCheckError(f"data.stills.frames must be the tubelet size ({tubelet}: one temporal token) or "
                                   f"the longest clip length ({max(fpcs)}), got {frames!r}.")
        if fpcs[index] != frames:
            raise StillsCheckError(f"data.stills.frames is {frames} but the stills manifest's dataset_fpcs entry is "
                                   f"{fpcs[index]}.")
    return {"index": index, "manifest": manifest, "share": float(share), "vendors": sorted(vendors),
            "frames": int(fpcs[index])}


def check_training_stills(cfgs_data, exclusion_csv):
    """The trainer's start-up check. Every manifest except `data.stills.manifest` must hold no image row, and that
    one only image rows; with stills, `data.exclusion_list` is required and the stills folder must pass
    `verify_stills_dir`. Returns None without stills, else a record for the run folder (`stills_check.json`)."""
    cfg = check_stills_config(cfgs_data)
    stills_manifest = cfg["manifest"] if cfg else None
    problems = []
    for i, path in enumerate(cfgs_data.get("datasets") or []):
        if path != stills_manifest and not os.path.isfile(path):
            continue  # holds no image row; the data loader reports the missing manifest itself.
        images, rows = count_image_rows(path)
        if path == stills_manifest:
            if images != rows:
                problems.append(f"the stills manifest (datasets[{i}]) has {rows - images} rows that are not images")
        elif images:
            problems.append(f"datasets[{i}] has {images} image rows: stills enter training only through data.stills "
                            "(a manifest built by data/retrain_stills.py)")
    if problems:
        raise StillsCheckError("; ".join(problems) + ".")
    if cfg is None:
        return None
    if not exclusion_csv:
        raise StillsCheckError("data.stills needs data.exclusion_list: the stills are checked against it.")
    record = verify_stills_dir(stills_manifest, vendors=cfg["vendors"], exclusion_csv=exclusion_csv)
    # `frames`: the static clip length of a still (no frame rate or frame step applies to it).
    record.update(share=cfg["share"], datasets_index=cfg["index"], frames=cfg["frames"])
    return record


def run_record_entry(stills):
    """What `run_record.jsonl` keeps about `data.stills`: the manifest's MANIFEST.json checksum and counts, the
    vendor allow-list and the share. Never raises (the start-up check raises instead)."""
    if not stills or not isinstance(stills, dict):
        return None
    entry = {"manifest": stills.get("manifest"), "share": stills.get("share"), "vendors": stills.get("vendors")}
    if stills.get("frames") is not None:  # recorded only when set, so the records of v2 runs do not change.
        entry["frames"] = stills.get("frames")
    manifest = stills.get("manifest")
    try:
        stills_dir = os.path.dirname(os.path.abspath(manifest))
        path = os.path.join(stills_dir, MANIFEST_FILE)
        with open(path) as f:
            built = json.load(f)
        entry.update(
            manifest_json_sha256=sha256_file(path),
            stills_csv_sha256=(built.get("outputs") or {}).get(STILLS_CSV, {}).get("sha256"),
            vendors_built=(built.get("vendors") or {}).get("allowed"),
            stills=(built.get("final") or {}).get("stills"),
        )
    except Exception as e:  # recorded, not raised: the start-up check reports the problem.
        entry["error"] = type(e).__name__
    return entry
