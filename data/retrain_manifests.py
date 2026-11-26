# data/retrain_manifests.py

"""Encoder-retrain manifests: a post-filter over a published archive manifest, not a new cohort build.

The archive build (patient splits, exam type, decoding check, acquisition mode) stays as published; this stage takes
its per-video table (`videos.parquet`) and removes, in order and with a reason per clip:

    base_split           rows of other splits than --splits
    base_not_valid       rows the base build did not keep (--valid-column, default `in_inclusive`)
    excluded_patient     patients of the frozen exclusion list (--exclusion `exclusion_patients.csv`, required; its
                         sha256 is checked against its MANIFEST.json and recorded), matched on the normalised
                         patient id and on the study's patient (`study_patient_map.csv` beside it, or --study-map);
                         the written manifests then pass the trainer's overlap check (exclusion_check.py)
    drop_patients:<name> every clip of the patients of a list (--drop-patients name=csv, column patient_id, compared
                         normalised: e.g. the feature-monitor patients of data/build_pretrain_monitor.py)
    drop_list:<name>     clips of a path list (--drop-list name=csv: e.g. de-identification deletions, black clips)
    video_unavailable    the MP4 is missing or its first frame does not decode (from the `frame-hash` pass)
    <screen rules>       content screening from DICOM headers (SCREEN_RULES, from the `headers` pass)
    duplicate_first_frame  a clip whose first frame is identical to an earlier kept clip's (blank frames never match)
    view_missing         clips --views gives no label (only with --drop-missing-views MAX, which stops the build when
                         more than MAX kept clips lack one: a wrong --views file cannot silently empty the manifest)
    other_cap            OTHER clips above --other-cap-share of the manifest (deterministic by path hash)

Every eligible study of every remaining patient is kept (selection by study: no one-study-per-patient draw).
Colour Doppler is kept: no rule looks at the acquisition mode.

The two expensive passes do not depend on view labels and run once; `build` is minutes and is rerun whenever the
view labels (--views) or the view families change:

    headers     one DICOM header read per clip: ImageType, SOP class, SourceImageSequence, ECG, manufacturer,
                ultrasound regions. Resumable (parts per chunk of rows).
    frame-hash  the first decoded frame of each MP4: SHA-1 of its pixels and whether it is blank. Resumable.
    build       the filters above, then `train.csv` (every kept clip), optionally one `train_<family>.csv` per view
                family with sqrt(n) `datasets_weights` (`datasets_snippet_<N>f.yaml` per --frames-per-clip N: the
                `datasets`, `datasets_weights` and `dataset_fpcs` keys, ready to paste under `data:`),
                `clips.parquet` (every input clip, its decision and reasons) and `provenance.json` (input sha256s,
                rule versions, counts per rule, output sha256s). Written in a temporary folder renamed into place.

Every output holds patient and study identifiers and paths: it must be written outside the repository.

Example:
    python data/retrain_manifests.py headers --base <archive>/manifests/videos.parquet \\
        --out <retrain>/headers.parquet --workers 32
    python data/retrain_manifests.py frame-hash --base <archive>/manifests/videos.parquet \\
        --out <retrain>/frame_hashes.parquet --workers 32
    python data/retrain_manifests.py build --base <archive>/manifests/videos.parquet \\
        --exclusion <exclusion>/<version>/exclusion_patients.csv --headers <retrain>/headers.parquet \\
        --frame-hashes <retrain>/frame_hashes.parquet --views <view predictions>.parquet --drop-missing-views 20 \\
        --families configs/data/pretrain_view_families_v2.yaml --frames-per-clip 16 32 \\
        --other-cap-share 0.25 --out <retrain>/manifests_v1
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clip_screen  # noqa: E402
from build_manifests import REPO_ROOT, ensure_outside_repo, git_commit, sha256  # noqa: E402

if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
from src.datasets.utils import exclusion_check  # noqa: E402  (shared with the load-time overlap check)

STAGE_VERSION = "retrain_manifests_v1"
GE_VENDORS = clip_screen.GE_HEADER_VENDORS
ANALYSIS_CONTENT = clip_screen.ANALYSIS_CONTENT  # '0000': a display composed after acquisition.
KNOWN_GE_CONTENTS = clip_screen.GE_IMAGE_CONTENTS  # '0001' tissue, '0011' tissue + colour, '0000'.
# GE Vingmed codes of 3D renders and multi-panel displays (radar_pilot.MULTIPANEL_3D_CODES: 22 labelled clips).
MULTIPANEL_3D_VENDOR, MULTIPANEL_3D_CODES = "GE Vingmed Ultrasound", ("0041", "0051")
ULTRASOUND_IMAGE_CLASSES = clip_screen.ULTRASOUND_IMAGE_CLASSES
# Content screening from the header pass, in the order they are applied. `default` says whether `build` applies the
# rule without being asked; `--screen` names the rules explicitly.
SCREEN_RULES = {
    "not_ultrasound_image": {"version": "sop_class_v1", "default": True,
                             "rule": "SOP Class UID present and not an ultrasound image class"},
    "analysis_screen": {"version": "ge_header_v1", "default": True,
                        "rule": "GE vendor, ImageType[3] == '0000', no SourceImageSequence, no ECG "
                                "(clip_screen hybrid rule, GE branch)"},
    "measurement_header": {"version": "imagetype_measure_v1", "default": True,
                           "rule": "ImageType contains MEASURE (any vendor)"},
    "3d_multipanel": {"version": "ge_code_v1", "default": True,
                      "rule": "GE Vingmed ImageType[3] in ('0041', '0051')"},
    "multipanel_regions": {"version": "regions_v1", "default": True,
                           "rule": "3 or more ultrasound regions, or 2 or more regions all of one data type "
                                   "(side-by-side panels of one mode); tissue + colour pairs are kept"},
    "unusual_content": {"version": "ge_code_v1", "default": False,
                        "rule": "GE ImageType[3] outside 0000/0001/0011/0041/0051"},
}
HEADER_TAGS = ["ImageType", "SourceImageSequence", "HeartRate", "RWaveTimeVector", "SOPClassUID", "Manufacturer",
               "SequenceOfUltrasoundRegions"]
HEADER_COLUMNS = ("read_status", "image_type", "image_content", "measure_flag", "source_image", "ecg", "sop_class",
                  "manufacturer", "n_regions", "region_types")
BLANK_STD = 2.0       # a first frame whose pixel std is below this is blank (black or flat): never a duplicate.
FRAME_COLUMNS = ("frame_status", "frame_sha1", "frame_blank", "height", "width")
CHUNK_ROWS = 20000    # rows per resumable part of a pass.
BASE_COLUMNS = ("patient_id", "study_id", "split", "view", "video_path")


# --------------------------------------------------------------------------- #
#  Per-clip passes
# --------------------------------------------------------------------------- #

def read_header(path):
    """The header fields the screen uses, from one read that stops before the pixels. Same semantics as
    `clip_screen.dicom_header_evidence` (content = fourth ImageType value). A missing file or an unparsable header is
    a status, not an error; any other OSError (the storage) stops the pass, which then resumes from its parts."""
    import pydicom

    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return {"read_status": "missing"}
    with f:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=HEADER_TAGS)
            values = [str(v) for v in (ds.get("ImageType") or [])]
            regions = list(ds.get("SequenceOfUltrasoundRegions") or [])
            types = [str(getattr(r, "RegionDataType", "")) for r in regions]
            out = {"read_status": "ok", "image_type": "\\".join(values),
                   "image_content": values[3] if len(values) > 3 else "", "measure_flag": "MEASURE" in values,
                   "source_image": "SourceImageSequence" in ds,
                   "ecg": "HeartRate" in ds or "RWaveTimeVector" in ds,
                   "sop_class": str(ds.get("SOPClassUID") or ""), "manufacturer": str(ds.get("Manufacturer") or ""),
                   "n_regions": len(regions), "region_types": ",".join(types)}
        except (MemoryError, OSError):
            raise
        except Exception:
            return {"read_status": "unparsable"}
    return out


def first_frame(path):
    """SHA-1 of the first decoded frame (pixels and shape) and whether it is blank."""
    import cv2

    if not os.path.exists(path):
        return {"frame_status": "missing"}
    cap = cv2.VideoCapture(path)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        return {"frame_status": "unreadable"}
    digest = hashlib.sha1(frame.tobytes() + repr(frame.shape).encode()).hexdigest()
    return {"frame_status": "ok", "frame_sha1": digest, "frame_blank": bool(float(frame.std()) < BLANK_STD),
            "height": int(frame.shape[0]), "width": int(frame.shape[1])}


def _init_worker():
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


PASSES = {"headers": (read_header, "dicom_path", HEADER_COLUMNS),
          "frame-hash": (first_frame, "video_path", FRAME_COLUMNS)}


def pass_items(base, key, splits, valid_column):
    """The sorted unique paths a pass reads: rows of `splits` (all when None) that the base build kept."""
    df = read_table(base, [c for c in (key, "split", valid_column) if c])
    if splits:
        df = df[df.split.isin(splits)]
    if valid_column:
        df = df[df[valid_column].fillna(False).astype(bool)]
    return sorted(df[key].dropna().astype(str).unique())


def run_pass(name, items, out, workers, chunk_rows=CHUNK_ROWS, mapper=None):
    """Apply PASSES[name] to `items` in chunks, each written as a part (named by its index and the hash of its paths,
    so a rerun on the same items skips the parts already written), then join the parts into `out`."""
    fn, key, columns = PASSES[name]
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    expected = []
    pool = None if mapper else get_context("fork").Pool(workers, initializer=_init_worker)
    try:
        for i, start in enumerate(range(0, len(items), chunk_rows)):
            chunk = items[start:start + chunk_rows]
            tag = hashlib.sha256("\n".join(chunk).encode()).hexdigest()[:16]
            part = os.path.join(parts_dir, f"part-{i:06d}-{tag}.parquet")
            expected.append(part)
            if os.path.exists(part):
                continue
            rows = (mapper or pool.map)(fn, chunk, **({} if mapper else {"chunksize": 16}))
            df = pd.DataFrame(list(rows), columns=list(columns))
            df.insert(0, key, chunk)
            tmp = part + f".tmp-{os.getpid()}"
            df.to_parquet(tmp, index=False)
            os.replace(tmp, part)
            print(f"[{name}] part {i + 1}/{math.ceil(len(items) / chunk_rows)}: {len(chunk)} rows", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    table = (pd.concat([pd.read_parquet(p) for p in expected], ignore_index=True) if expected
             else pd.DataFrame(columns=[key, *columns]))
    tmp = out + f".tmp-{os.getpid()}"
    table.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    status = table.columns[1]
    info = {"created_utc": now(), "stage": STAGE_VERSION, "pass": name, "git_commit": git_commit(),
            "rows": int(len(table)), status: {str(k): int(v) for k, v in table[status].value_counts().items()},
            "output_sha256": sha256(out)}
    with open(out + ".info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[{name}] {len(table)} rows -> {out}; {info[status]}")
    return table


# --------------------------------------------------------------------------- #
#  Build
# --------------------------------------------------------------------------- #

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read_table(path, columns=None):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        names = pq.ParquetFile(path).schema_arrow.names
        missing = [c for c in (columns or []) if c not in names]
        if missing:
            raise SystemExit(f"{path} is missing columns {missing}.")
        return pd.read_parquet(path, columns=columns)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    missing = [c for c in (columns or []) if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns {missing}.")
    return df[columns] if columns else df


def stable_rank(paths, seed):
    """A per-path key that orders clips the same way on every run and machine."""
    return paths.map(lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())


def load_exclusion(path, study_map):
    """(excluded patient ids, studies of those patients, the study map used, the list's sha256), read with the
    load-time check's own loaders (`src/datasets/utils/exclusion_check.py`) so both compare ids the same way. The
    list must match the sha256 frozen in the MANIFEST.json beside it when there is one. A missing or empty list
    stops the build: training without it could leak evaluation patients. `study_map` None takes the
    `study_patient_map.csv` beside the list when it exists; "" uses none."""
    if not path or not os.path.isfile(path):
        raise SystemExit(f"--exclusion {path!r} does not exist: the frozen patient exclusion list is required.")
    try:
        patients, digest, _ = exclusion_check.load_excluded_patients(path)
    except exclusion_check.ExcludedPatientsError as e:
        raise SystemExit(f"--exclusion: {e}")
    if not patients:
        raise SystemExit(f"--exclusion {path} lists no patient: refusing to build without exclusions.")
    if study_map is None:
        beside = os.path.join(os.path.dirname(os.path.abspath(path)), exclusion_check.STUDY_MAP_FILE)
        study_map = beside if os.path.exists(beside) else ""
    studies = set()
    if study_map:
        pairs = exclusion_check.load_study_map(study_map)
        studies = set(pairs.loc[pairs.patient.isin(patients), "study"])
    return set(patients), studies, study_map, digest


def load_families(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("families"), dict) or not cfg["families"]:
        raise SystemExit(f"{path}: expected a mapping with a non-empty `families` mapping.")
    if cfg.get("weighting", "sqrt") not in ("sqrt", "proportional", "equal"):
        raise SystemExit(f"{path}: weighting must be sqrt, proportional or equal.")
    view_to_family = {}
    for family, views in cfg["families"].items():
        if not str(family).replace("_", "").isalnum():
            raise SystemExit(f"{path}: family name {family!r} must be alphanumeric (it names a file).")
        for v in views or []:
            if v in view_to_family:
                raise SystemExit(f"{path}: view {v} is in two families.")
            view_to_family[v] = family
    return cfg, view_to_family


def family_weights(counts, weighting):
    """`datasets_weights` per family: each family's total sampling mass (the loader spreads it evenly over the
    family's clips), normalised to sum to 1."""
    n = pd.Series(counts, dtype=float)
    w = {"sqrt": np.sqrt(n), "proportional": n, "equal": n.where(n == 0, 1.0)}[weighting]
    return (w / w.sum()).to_dict()


def screen_flags(df, rules):
    """One boolean column per screening rule (True: the rule removes the clip), from the header columns."""
    ok = df.read_status.eq("ok")
    vendor = df.manufacturer.where(df.manufacturer.fillna("").ne(""), df.get("vendor"))
    ge = vendor.isin(GE_VENDORS)
    content = df.image_content.fillna("")
    sop = df.sop_class.fillna("")
    types = df.region_types.fillna("").str.split(",")
    n_regions = df.n_regions.fillna(0).astype(int)
    one_type = types.map(lambda t: len(set(t)) == 1 and t != [""])
    flags = {
        "not_ultrasound_image": ok & sop.ne("") & ~sop.isin(ULTRASOUND_IMAGE_CLASSES),
        "analysis_screen": (ok & ge & content.eq(ANALYSIS_CONTENT) & ~df.source_image.fillna(False).astype(bool)
                            & ~df.ecg.fillna(False).astype(bool)),
        "measurement_header": ok & df.measure_flag.fillna(False).astype(bool),
        "3d_multipanel": ok & vendor.eq(MULTIPANEL_3D_VENDOR) & content.isin(MULTIPANEL_3D_CODES),
        "multipanel_regions": ok & ((n_regions >= 3) | ((n_regions >= 2) & one_type)),
        "unusual_content": ok & ge & content.ne("") & ~content.isin((*KNOWN_GE_CONTENTS, *MULTIPANEL_3D_CODES)),
    }
    return pd.DataFrame({r: flags[r] for r in rules}, index=df.index)


def build(args):
    ensure_outside_repo(args.out, "--out")
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        raise SystemExit(f"--out {out} exists: builds are never overwritten, choose a new folder.")
    rules = args.screen if args.screen is not None else [r for r, s in SCREEN_RULES.items() if s["default"]]
    unknown = [r for r in rules if r not in SCREEN_RULES]
    if unknown:
        raise SystemExit(f"--screen: unknown rules {unknown}; known: {list(SCREEN_RULES)}.")
    if rules and not args.headers:
        raise SystemExit("Content screening needs --headers (the `headers` pass), or pass `--screen` with no rule "
                         "to build without screening (recorded in provenance.json).")
    if args.other_cap_share is not None and not 0 <= args.other_cap_share < 1:
        raise SystemExit("--other-cap-share must be in [0, 1).")
    if args.allow_missing_views and args.drop_missing_views is not None:
        raise SystemExit("--allow-missing-views keeps unlabelled clips, --drop-missing-views drops them: pass one.")
    if args.drop_missing_views is not None and args.drop_missing_views < 0:
        raise SystemExit("--drop-missing-views must be a count of clips (0 or more).")
    if args.families and not args.frames_per_clip:
        raise SystemExit("--families needs --frames-per-clip (the arms' frames per clip, e.g. 16 32): the snippet's "
                         "`dataset_fpcs` must have one entry per family manifest.")
    if args.frames_per_clip and not args.families:
        raise SystemExit("--frames-per-clip is only used with --families.")
    if args.frames_per_clip and (min(args.frames_per_clip) < 1
                                 or len(set(args.frames_per_clip)) != len(args.frames_per_clip)):
        raise SystemExit("--frames-per-clip: distinct positive frame counts.")
    excluded_patients, excluded_studies, study_map, _ = load_exclusion(args.exclusion, args.study_map)
    families_cfg, view_to_family = load_families(args.families) if args.families else (None, None)

    inputs = {}

    def record(name, path, rows=None):
        inputs[name] = {"path": os.path.abspath(path), "sha256": sha256(path)}
        if rows is not None:
            inputs[name]["rows"] = int(rows)

    if args.base.endswith(".parquet"):
        import pyarrow.parquet as pq
        names = set(pq.ParquetFile(args.base).schema_arrow.names)
    else:
        names = set(pd.read_csv(args.base, nrows=0).columns)
    optional = [c for c in ("dicom_path", "vendor") if c in names]
    df = read_table(args.base, list(dict.fromkeys([*BASE_COLUMNS, *optional,
                                                   *([args.valid_column] if args.valid_column else [])])))
    record("base", args.base, len(df))
    record("exclusion", args.exclusion)
    if args.families:
        record("families", args.families)
    inputs["exclusion"]["patients"] = len(excluded_patients)
    if study_map:
        record("study_map", study_map)
        inputs["study_map"]["excluded_studies"] = len(excluded_studies)
    if df.video_path.duplicated().any():
        raise SystemExit(f"--base has {int(df.video_path.duplicated().sum())} repeated video paths.")
    df = df.sort_values("video_path", kind="mergesort").reset_index(drop=True)
    df["patient_id"] = exclusion_check.normalize_patient(df.patient_id)
    df["study_id"] = exclusion_check.normalize_study(df.study_id)
    df["base_view"] = df.view
    found = int(df.patient_id[df.patient_id.isin(excluded_patients)].nunique())
    inputs["exclusion"]["patients_in_base"] = found
    if not found:
        raise SystemExit("No patient of --exclusion is in --base (any split): the ids are probably not normalised "
                         "alike, so the exclusion would silently do nothing.")

    if args.views:
        vw = read_table(args.views, ["video_path", args.views_column]).drop_duplicates("video_path")
        record("views", args.views, len(vw))
        df["view"] = df.video_path.map(vw.set_index("video_path")[args.views_column])
        inputs["views"]["column"] = args.views_column

    reasons = pd.DataFrame(index=df.index)
    reasons["base_split"] = ~df.split.isin(args.splits)
    if args.valid_column:
        reasons["base_not_valid"] = ~df[args.valid_column].fillna(False).astype(bool)
    reasons["excluded_patient"] = df.patient_id.isin(excluded_patients) | df.study_id.isin(excluded_studies)
    for item in args.drop_patients or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--drop-patients {item!r}: expected name=path.")
        dp = read_table(path)
        if "patient_id" not in dp.columns:
            raise SystemExit(f"--drop-patients {path}: needs a patient_id column.")
        ids = set(exclusion_check.normalize_patient(dp.patient_id).dropna())
        record(f"drop_patients:{name}", path, len(dp))
        hit = df.patient_id.isin(ids)
        inputs[f"drop_patients:{name}"].update(patients=len(ids), patients_in_base=int(df.patient_id[hit].nunique()))
        if ids and not hit.any():
            raise SystemExit(f"--drop-patients {name}: no listed patient is in --base (any split): the ids are "
                             "probably not normalised alike, so the drop would silently do nothing.")
        reasons[f"drop_patients:{name}"] = hit
    for item in args.drop_list or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--drop-list {item!r}: expected name=path.")
        dl = read_table(path)
        column = "avi_path" if "avi_path" in dl.columns else "video_path"
        if column not in dl.columns:
            raise SystemExit(f"--drop-list {path}: needs an avi_path or video_path column.")
        record(f"drop_list:{name}", path, len(dl))
        reasons[f"drop_list:{name}"] = df.video_path.isin(set(dl[column].dropna()))

    diagnostics = {}
    frame = None
    if args.frame_hashes:
        frame = read_table(args.frame_hashes, ["video_path", *FRAME_COLUMNS]).drop_duplicates("video_path")
        record("frame_hashes", args.frame_hashes, len(frame))
        frame = frame.set_index("video_path").reindex(df.video_path).reset_index(drop=True)
        reasons["video_unavailable"] = frame.frame_status.isin(["missing", "unreadable"])
        candidate = ~reasons.any(axis=1)
        diagnostics["candidates_without_frame_hash"] = int((candidate & frame.frame_status.isna()).sum())

    if rules or args.headers:
        if not args.headers:
            raise SystemExit("--headers is required for screening.")
        if "dicom_path" not in df.columns:
            raise SystemExit("--base needs a dicom_path column to join the header pass.")
        hd = read_table(args.headers, ["dicom_path", *HEADER_COLUMNS]).drop_duplicates("dicom_path")
        record("headers", args.headers, len(hd))
        hd = hd.set_index("dicom_path").reindex(df.dicom_path).reset_index(drop=True)
        hd["vendor"] = df["vendor"] if "vendor" in df else None
        flags = screen_flags(hd, list(SCREEN_RULES))
        candidate = ~reasons.any(axis=1)
        diagnostics["screen_would_remove_among_candidates"] = {r: int((flags[r] & candidate).sum()) for r in flags}
        status = hd.read_status.fillna("not_scanned")
        diagnostics["header_status_among_candidates"] = {str(k): int(v) for k, v in
                                                         status[candidate].value_counts().items()}
        unscreened = candidate & status.ne("ok")
        if unscreened.any() and args.unscreened == "fail":
            raise SystemExit(f"{int(unscreened.sum())} candidate clips have no readable header in --headers "
                             f"({diagnostics['header_status_among_candidates']}); rerun the headers pass, or "
                             "pass --unscreened keep|drop.")
        if args.unscreened == "drop":
            reasons["header_unavailable"] = status.ne("ok")
        vendor = hd.manufacturer.where(hd.manufacturer.fillna("").ne(""), hd.vendor)
        diagnostics["non_ge_candidates_without_header_convention"] = int((candidate & ~vendor.isin(GE_VENDORS)).sum())
        for r in rules:
            reasons[r] = flags[r]

    if frame is not None:
        kept = ~reasons.any(axis=1)
        hashable = kept & frame.frame_status.eq("ok") & ~frame.frame_blank.fillna(False).astype(bool)
        order = df.loc[hashable].sort_values(["study_id", "video_path"], kind="mergesort")
        first_of = order.groupby(frame.frame_sha1[order.index], sort=False).video_path.transform("first")
        dup = pd.Series(False, index=df.index)
        dup[order.index] = order.video_path.ne(first_of)
        keeper_study = df.set_index("video_path").study_id
        same_study = dup & (df.study_id == first_of.reindex(df.index).map(keeper_study))
        diagnostics["duplicates"] = {"within_study": int(same_study.sum()),
                                     "across_studies": int((dup & ~same_study).sum()),
                                     "blank_first_frames_kept": int((kept & frame.frame_blank.fillna(False)
                                                                     .astype(bool)).sum())}
        reasons["duplicate_first_frame"] = dup

    # View-dependent stages last: rerunning with new view labels changes nothing above.
    kept = ~reasons.any(axis=1)
    missing_view = kept & df.view.isna()
    n_missing = int(missing_view.sum())
    policy = ("drop" if args.drop_missing_views is not None else "label_missing" if args.allow_missing_views
              else "fail")
    view_labels = {"source": "--views" if args.views else "base view column", "policy": policy,
                   "kept_clips_without_label": n_missing, "max_dropped": args.drop_missing_views,
                   "reason": "the view labels have no row for the clip (e.g. a clip the view classifier could "
                             "not read)"}
    if policy == "drop":
        if n_missing > args.drop_missing_views:
            raise SystemExit(f"{n_missing} kept clips have no view label, more than --drop-missing-views "
                             f"{args.drop_missing_views}: check that --views labels this --base table.")
        reasons["view_missing"] = df.view.isna()
        kept = ~reasons.any(axis=1)
    elif n_missing:
        if policy == "fail":
            raise SystemExit(f"{n_missing} kept clips have no view label (--views covers them all, or pass "
                             "--drop-missing-views MAX to drop them, or --allow-missing-views to label them "
                             "<missing>).")
        df.loc[df.view.isna(), "view"] = "<missing>"
    reasons["other_cap"] = False
    cap = None
    if args.other_cap_share is not None:
        is_other = kept & df.view.eq(args.other_label)
        n_rest = int((kept & ~is_other).sum())
        limit = int(math.floor(args.other_cap_share / (1 - args.other_cap_share) * n_rest))
        cap = {"share": args.other_cap_share, "label": args.other_label, "other_before": int(is_other.sum()),
               "limit": limit, "seed": args.seed}
        if is_other.sum() > limit:
            rank = stable_rank(df.video_path[is_other], args.seed).sort_values(kind="mergesort")
            reasons.loc[rank.index[limit:], "other_cap"] = True
        cap["other_after"] = int(min(is_other.sum(), limit))

    order = list(reasons.columns)
    first = reasons.idxmax(axis=1).where(reasons.any(axis=1), "")
    df["keep"] = ~reasons.any(axis=1)
    df["drop_reason"] = first
    joined = np.full(len(df), "", dtype=object)
    for c in order:  # vectorised: millions of rows.
        joined = joined + np.where(reasons[c].to_numpy(), c + ";", "")
    df["reasons"] = pd.Series(joined, index=df.index, dtype=object).str.rstrip(";")
    final = df[df.keep]
    leak = final.patient_id.isin(excluded_patients) | final.study_id.isin(excluded_studies)
    if leak.any():  # cannot happen by construction; checked because a leak would void the evaluation.
        raise SystemExit("Internal error: an excluded patient reached the manifest.")

    if view_to_family is not None:
        unmapped = sorted(set(final.view) - set(view_to_family))
        if unmapped:
            counts = final.view.value_counts()
            raise SystemExit(f"{args.families} does not map views {[(v, int(counts[v])) for v in unmapped]}: add "
                             "them to a family (and bump its version).")
        df["family"] = df.view.map(view_to_family)
        final = df[df.keep]

    tmp = f"{out}.partial-{os.getpid()}"
    os.makedirs(tmp)
    try:
        outputs = {}

        def write_manifest(name, rows):
            path = os.path.join(tmp, name)
            rows[["video_path"]].assign(label=0).to_csv(path, sep=" ", header=False, index=False)
            outputs[name] = {"rows": int(len(rows))}

        write_manifest("train.csv", final)
        snippet = None
        if view_to_family is not None:
            counts = {f: int((final.family == f).sum()) for f in families_cfg["families"]}
            nonempty = {f: n for f, n in counts.items() if n > 0}
            weights = family_weights(nonempty, families_cfg.get("weighting", "sqrt"))
            for f in nonempty:
                write_manifest(f"train_{f}.csv", final[final.family == f])
            snippet = {"families_version": families_cfg.get("version"),
                       "weighting": families_cfg.get("weighting", "sqrt"), "clips": counts, "weights": weights,
                       "frames_per_clip": list(args.frames_per_clip)}
            for fpc in args.frames_per_clip:
                name = f"datasets_snippet_{fpc}f.yaml"
                with open(os.path.join(tmp, name), "w") as f:
                    f.write(f"# {STAGE_VERSION}, families {families_cfg.get('version')}, "
                            f"weighting {families_cfg.get('weighting', 'sqrt')}, {fpc} frames per clip. Paste under "
                            "`data:`, replacing `datasets` and `dataset_fpcs`.\n"
                            "# With datasets_weights the loader samples clips with replacement "
                            "(DistributedWeightedSampler).\n")
                    yaml.safe_dump({"datasets": [os.path.join(out, f"train_{f}.csv") for f in nonempty],
                                    "datasets_weights": [round(float(weights[f]), 6) for f in nonempty],
                                    "dataset_fpcs": [int(fpc)] * len(nonempty)},
                                   f, sort_keys=False)
                outputs[name] = {}
        keep_cols = [c for c in ("video_path", "patient_id", "study_id", "split", "base_view", "view", "family",
                                 "keep", "drop_reason", "reasons") if c in df]
        df[keep_cols].to_parquet(os.path.join(tmp, "clips.parquet"), index=False)
        outputs["clips.parquet"] = {"rows": int(len(df))}
        for name in outputs:
            outputs[name]["sha256"] = sha256(os.path.join(tmp, name))
        try:  # the trainer's own overlap check, on the files as written: one more guard against a leak.
            overlap = exclusion_check.assert_no_excluded_patients(
                [os.path.join(tmp, n) for n in outputs if n.endswith(".csv")], args.exclusion,
                study_map=study_map or False)
        except exclusion_check.ExcludedPatientsError as e:
            raise SystemExit(f"The overlap check refused the new manifests: {e}")
        overlap["manifests"] = [os.path.join(out, os.path.basename(m)) for m in overlap["manifests"]]

        waterfall, left = [], ~pd.Series(False, index=df.index)
        for c in order:
            removed = left & reasons[c]
            left = left & ~reasons[c]
            waterfall.append({"rule": c, "removed": int(removed.sum()), "any": int(reasons[c].sum()),
                              "clips_left": int(left.sum()), "studies_left": int(df.study_id[left].nunique()),
                              "patients_left": int(df.patient_id[left].nunique())})
        spp = final.groupby("patient_id").study_id.nunique()
        info = {
            "created_utc": now(), "stage": STAGE_VERSION, "command": sys.argv, "git_commit": git_commit(),
            "code_sha256": {"data/retrain_manifests.py": sha256(os.path.abspath(__file__)),
                            "data/clip_screen.py": sha256(os.path.abspath(clip_screen.__file__))},
            "inputs": inputs,
            "selection": {"splits": args.splits, "valid_column": args.valid_column,
                          "by_study": "every eligible study of every non-excluded patient",
                          "studies_per_patient": {"max": int(spp.max()) if len(spp) else 0,
                                                  "mean": float(spp.mean()) if len(spp) else 0.0}},
            "screen": {"rules": {r: SCREEN_RULES[r] for r in rules}, "unscreened": args.unscreened,
                       "blank_std": BLANK_STD, **diagnostics},
            "overlap_check": overlap,
            "view_labels": view_labels,
            "other_cap": cap,
            "families": snippet,
            "waterfall": waterfall,
            "final": {"clips": int(len(final)), "studies": int(final.study_id.nunique()),
                      "patients": int(final.patient_id.nunique()),
                      "views": {str(k): int(v) for k, v in final.view.value_counts().sort_index().items()}},
            "outputs": outputs,
        }
        with open(os.path.join(tmp, "provenance.json"), "w") as f:
            json.dump(info, f, indent=2, default=str)
        if os.path.exists(out):
            raise SystemExit(f"--out {out} appeared during the build; the build is left in {tmp}.")
        os.rename(tmp, out)
    except BaseException:
        if os.path.isdir(tmp) and not os.path.exists(out):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"[build] {len(final)} clips, {info['final']['studies']} studies, {info['final']['patients']} patients "
          f"-> {out}")
    for w in waterfall:
        print(f"  {w['rule']:<28} -{w['removed']:>9}  left {w['clips_left']:>9}")
    if n_missing:
        action = {"drop": "dropped (view_missing)", "label_missing": "labelled <missing>"}[policy]
        print(f"[build] {n_missing} otherwise kept clips had no view label: {action}"
              + (f"; at most {args.drop_missing_views} allowed" if policy == "drop" else ""))
    return info


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in PASSES:
        s = sub.add_parser(name)
        s.add_argument("--base", required=True, help="per-video table of the published build (videos.parquet)")
        s.add_argument("--out", required=True)
        s.add_argument("--workers", type=int, default=16)
        s.add_argument("--splits", nargs="*", default=["train"], help="base splits to read (none: all)")
        s.add_argument("--valid-column", default="in_inclusive", help="'' to read every row of those splits")
    b = sub.add_parser("build")
    b.add_argument("--base", required=True)
    b.add_argument("--exclusion", required=True, help="frozen patient exclusion CSV (column patient_id)")
    b.add_argument("--study-map", help="CSV study_id,patient_id (default: study_patient_map.csv beside --exclusion; "
                                       "'' for none): also exclude the studies of excluded patients")
    b.add_argument("--headers", help="output of the headers pass")
    defaults = [r for r, s in SCREEN_RULES.items() if s["default"]]
    b.add_argument("--screen", nargs="*", help=f"screening rules (default: {defaults}); give the flag alone to "
                                               "screen nothing")
    b.add_argument("--unscreened", choices=("fail", "keep", "drop"), default="fail",
                   help="candidate clips whose header was not read")
    b.add_argument("--frame-hashes", help="output of the frame-hash pass (duplicates, missing videos)")
    b.add_argument("--drop-patients", action="append",
                   help="name=csv with a patient_id column: every clip of these patients is removed (reason "
                        "drop_patients:<name>), e.g. monitor=<monitor>/monitor_patients.csv from "
                        "data/build_pretrain_monitor.py")
    b.add_argument("--drop-list", action="append", help="name=csv with an avi_path or video_path column")
    b.add_argument("--views", help="view labels (video_path + --views-column) replacing the base table's view")
    b.add_argument("--views-column", default="view")
    b.add_argument("--allow-missing-views", action="store_true",
                   help="keep clips without a view label, labelled <missing>")
    b.add_argument("--drop-missing-views", type=int, metavar="MAX",
                   help="drop clips without a view label (reason view_missing, counted in provenance.json); stop "
                        "when more than MAX otherwise kept clips lack one")
    b.add_argument("--other-cap-share", type=float, help="most share of the manifest OTHER may make, e.g. 0.25")
    b.add_argument("--other-label", default="OTHER")
    b.add_argument("--families", help="view families YAML (configs/data/pretrain_view_families_v2.yaml)")
    b.add_argument("--frames-per-clip", type=int, nargs="+",
                   help="with --families: frames per clip of the arms (e.g. 16 32); one datasets_snippet_<N>f.yaml "
                        "each, its `dataset_fpcs` one N per family manifest")
    b.add_argument("--splits", nargs="+", default=["train"])
    b.add_argument("--valid-column", default="in_inclusive", help="'' to keep every row of those splits")
    b.add_argument("--seed", type=int, default=0, help="orders the OTHER clips the cap keeps")
    b.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "build":
        build(args)
        return
    ensure_outside_repo(args.out, "--out")
    _, key, _ = PASSES[args.command]
    items = pass_items(args.base, key, args.splits, args.valid_column)
    print(f"[{args.command}] {len(items)} unique paths from {args.base}")
    run_pass(args.command, items, os.path.abspath(args.out), args.workers)


if __name__ == "__main__":
    main()
