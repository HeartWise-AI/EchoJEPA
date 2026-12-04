# data/build_pretrain_monitor.py

"""Build the fixed clip set of the pretraining feature monitor (`diagnostics.monitor`, app/vjepa_2_1/monitor.py).

The monitor encodes the same few thousand clips every `every_steps` updates and fits a cheap EF / view probe on
them. This script picks those clips, deterministically from `--seed`, from a labelled cohort table (the 10k study
probe cohort: one study per patient, a predicted view per clip, study-level visual LVEF):

  - patients: TRAINING patients only, in both the cohort table's split and the archive patient split
    (`--patient-splits`); never a patient of the frozen exclusion list (`--exclusion`, required) nor a study of one
    (`study_patient_map.csv` beside the list, or `--study-map`);
  - clips: any acquisition mode (B-mode and colour); not the `--exclude-views` (default OTHER), not a `--drop-list`
    path, not a study after `--max-year`; a clip must exist and be non-empty (a cheap check, no decoding);
  - per patient up to `--clips-per-patient` (default 2): one clip of an `--ef-views` view (default A4C, A2C) of a
    study with an LVEF target, then one clip of another view (any other view first, else the other EF view);
    patients without such an EF clip are not used;
  - patients are taken in a seeded order until `--clips` clips (default 4096, ~2,048 patients) are chosen; the
    clip list is then shuffled once (so the monitor's first 1,024 / 256 clips, used for LiDAR / token rank, are a
    random subset);
  - the probe split is by patient: half the patients `fit`, half `score`.
  - `--view-parents`: every view label is merged to its parent class first (the 20 classes the s5 view classifier is
    deployed at, src/datasets/utils/clip_conditioning.py: PSAX_MID -> PSAX, ...), so the monitor's view probe
    scores those 20 classes whichever classifier gave the labels; `--ef-views` and `--exclude-views` name parents.

Every choice is a sort on sha256(seed, key), so a missing file changes only its own patient's picks.

Outputs in `--out` (refused inside the repository and never overwritten; written to a temporary folder renamed into
place). They hold identifiers and paths: keep them private, outside the repository.

  monitor_clips.csv     `<video_path> 0` per line, the training manifest format (`diagnostics.monitor.clips`)
  monitor_labels.csv    path,split,ef,view,patient_id (`diagnostics.monitor.labels`); `ef` only on EF-view clips
  monitor_patients.csv  patient_id (normalised): remove these patients from pretraining with
                        `data/retrain_manifests.py build --drop-patients monitor=<out>/monitor_patients.csv`
  MANIFEST.json         command, commit, inputs (path, sha256, rows), parameters, counts, output sha256s and the
                        result of the monitor's own file checks (counts only)

Before writing, the outputs pass the monitor's own validation (`MonitorConfig`, `MonitorLabels`) and the trainer's
overlap check against the exclusion list (`assert_no_excluded_patients`); a non-train or excluded patient in the
result is an error.

Example:
    python data/build_pretrain_monitor.py \\
        --videos <study_probe_10k>/cohort/videos.csv --targets <study_probe_10k>/targets/study_targets.csv \\
        --patient-splits <archive>/splits/patient_splits.csv \\
        --exclusion <exclusion>/v1/exclusion_patients.csv --max-year 2024 \\
        --out <encoder_retrain_v2>/monitor/v1
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_manifests import REPO_ROOT, ensure_outside_repo, git_commit, sha256  # noqa: E402

if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
from src.datasets.utils import exclusion_check  # noqa: E402

STAGE_VERSION = "pretrain_monitor_v1"
CLIPS_FILE, LABELS_FILE, PATIENTS_FILE, MANIFEST_FILE = (
    "monitor_clips.csv", "monitor_labels.csv", "monitor_patients.csv", "MANIFEST.json")
VIDEO_COLUMNS = ("patient_id", "study_id", "split", "view", "video_path")
# Archive paths are <root>/<year>/<patient>/<study>/<file> (as exclusion_check and the monitor assume).
PATIENT_DEPTH, YEAR_DEPTH = 3, 4


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def key(seed, *parts):
    """A sort key that orders items the same way on every run and machine."""
    return hashlib.sha256(":".join([str(seed), *map(str, parts)]).encode()).hexdigest()


def path_part(path, depth):
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    return parts[-depth] if len(parts) >= depth else None


def file_ok(path):
    """The cheap existence check: a regular, non-empty file."""
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def read_csv(path, columns=None):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path, columns=list(columns) if columns else None)
        return df.astype({c: "string" for c in df.columns if df[c].dtype == object})
    head = pd.read_csv(path, nrows=0).columns
    missing = [c for c in (columns or []) if c not in head]
    if missing:
        raise SystemExit(f"{os.path.basename(path)} is missing columns {missing}.")
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], usecols=list(columns) if columns else None)


def load_exclusion(path, study_map):
    """(excluded patients, their studies, the study map used, sha256); the list is required and non-empty."""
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


def train_patients(path, column, split_column, train_label):
    """Normalised patients whose every row in the archive split table is `train_label`."""
    table = read_csv(path, [column, split_column])
    pid = exclusion_check.normalize_patient(table[column])
    split = table[split_column].astype("string").str.strip().str.lower()
    frame = pd.DataFrame({"patient": pid, "train": split.eq(train_label.lower())}).dropna(subset=["patient"])
    everywhere = frame.groupby("patient")["train"].all()
    return set(everywhere.index[everywhere]), int(len(table))


def counts_of(series):
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def select(cands, ef_views, n_clips, per_patient, seed, exists=file_ok):
    """The chosen clips (rows of `cands`) and the number of files that failed the existence check.

    `cands` holds every eligible clip of every eligible patient with columns patient_id, video_path, view, ef_clip.
    Patients in sha256(seed, patient) order; within a patient, clips in sha256(seed, path) order."""
    cands = cands.assign(_k=[key(seed, "clip", p) for p in cands.video_path]).sort_values("_k", kind="mergesort")
    by_patient = {p: g for p, g in cands.groupby("patient_id", sort=False)}
    order = sorted(by_patient, key=lambda p: key(seed, "patient", p))
    chosen, failed = [], set()

    def first_existing(rows):
        for i, path in rows.video_path.items():
            if path in failed:
                continue
            if exists(path):
                return i
            failed.add(path)
        return None

    for patient in order:
        if len(chosen) >= n_clips:
            break
        g = by_patient[patient]
        first = first_existing(g[g.ef_clip])
        if first is None:
            continue
        picks = [first]
        if per_patient > 1:
            first_view = g.at[first, "view"]
            others = g[~g.view.isin(ef_views)]
            fallback = g[g.view.isin(ef_views) & g.view.ne(first_view)]
            for pool in (others, fallback):
                if len(picks) >= per_patient:
                    break
                extra = first_existing(pool.drop(index=picks, errors="ignore"))
                if extra is not None:
                    picks.append(extra)
        chosen += picks[: n_clips - len(chosen)]
    return cands.loc[chosen].drop(columns="_k"), len(failed)


def build(args):
    ensure_outside_repo(args.out, "--out")
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        raise SystemExit(f"--out {out} exists: monitor sets are never overwritten, choose a new folder.")
    if args.clips < 2 or args.clips_per_patient < 1:
        raise SystemExit("--clips must be at least 2 and --clips-per-patient at least 1.")
    ef_views = [v.strip() for v in args.ef_views.split(",") if v.strip()]
    exclude_views = [v.strip() for v in args.exclude_views.split(",") if v.strip()]
    if set(ef_views) & set(exclude_views):
        raise SystemExit("--ef-views and --exclude-views overlap.")

    inputs = {}

    def record(name, path, rows=None):
        inputs[name] = {"path": os.path.abspath(path), "sha256": sha256(path)}
        if rows is not None:
            inputs[name]["rows"] = int(rows)

    excluded, excluded_studies, study_map, _ = load_exclusion(args.exclusion, args.study_map)
    record("exclusion", args.exclusion)
    inputs["exclusion"]["patients"] = len(excluded)
    if study_map:
        record("study_map", study_map)
        inputs["study_map"]["excluded_studies"] = len(excluded_studies)
    archive_train, split_rows = train_patients(args.patient_splits, args.patient_column, args.split_column,
                                               args.train_label)
    record("patient_splits", args.patient_splits, split_rows)
    inputs["patient_splits"]["train_patients"] = len(archive_train)

    df = read_csv(args.videos, VIDEO_COLUMNS)
    record("videos", args.videos, len(df))
    if df.video_path.duplicated().any():
        raise SystemExit(f"--videos has {int(df.video_path.duplicated().sum())} repeated video paths.")
    df = df.sort_values("video_path", kind="mergesort").reset_index(drop=True)
    df["patient_id"] = exclusion_check.normalize_patient(df.patient_id)
    df["study_id"] = exclusion_check.normalize_study(df.study_id)
    if args.views:
        vw = read_csv(args.views, ["video_path", args.views_column]).drop_duplicates("video_path")
        record("views", args.views, len(vw))
        inputs["views"]["column"] = args.views_column
        df["view"] = df.video_path.map(vw.set_index("video_path")[args.views_column])
    df["view"] = df.view.astype("string").str.strip().replace("", pd.NA)
    if args.view_parents:
        from src.datasets.utils import clip_conditioning as cc

        names = df.view.dropna().unique()
        try:
            parent = {n: (cc.VIEWS + (pd.NA,))[cc.view_id(n)] for n in names}
        except cc.ConditioningError as e:
            raise SystemExit(f"--view-parents: {e}")
        df["view"] = df.view.map(parent).astype("string")

    targets = read_csv(args.targets, ["study_id", args.ef_column])
    record("targets", args.targets, len(targets))
    inputs["targets"]["column"] = args.ef_column
    ef = pd.to_numeric(targets[args.ef_column], errors="coerce")
    targets = pd.DataFrame({"study": exclusion_check.normalize_study(targets.study_id), "ef": ef})
    targets = targets[targets.ef.between(0, 100)].dropna().drop_duplicates("study")
    df["ef"] = df.study_id.map(targets.set_index("study").ef)

    reasons = pd.DataFrame(index=df.index)
    reasons["no_patient"] = df.patient_id.isna()
    reasons["cohort_not_train"] = df.split.astype("string").str.strip().str.lower().ne(args.train_label.lower())
    reasons["archive_not_train"] = ~df.patient_id.isin(archive_train)
    reasons["excluded_patient"] = df.patient_id.isin(excluded) | df.study_id.isin(excluded_studies)
    path_patient = exclusion_check.normalize_patient(df.video_path.map(lambda p: path_part(p, PATIENT_DEPTH)))
    reasons["path_patient_mismatch"] = path_patient.ne(df.patient_id).fillna(True).astype(bool)
    for item in args.drop_list or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--drop-list {item!r}: expected name=path.")
        dl = read_csv(path)
        column = "avi_path" if "avi_path" in dl.columns else "video_path"
        if column not in dl.columns:
            raise SystemExit(f"--drop-list {path}: needs an avi_path or video_path column.")
        record(f"drop_list:{name}", path, len(dl))
        reasons[f"drop_list:{name}"] = df.video_path.isin(set(dl[column].dropna()))
    if args.max_year is not None:
        year = pd.to_numeric(df.video_path.map(lambda p: path_part(p, YEAR_DEPTH)), errors="coerce")
        reasons["after_max_year"] = ~(year <= args.max_year)
    reasons["no_view"] = df.view.isna()
    reasons["excluded_view"] = df.view.isin(exclude_views).fillna(False).astype(bool)

    waterfall, left = [], pd.Series(True, index=df.index)
    for c in reasons.columns:
        removed = left & reasons[c]
        left &= ~reasons[c]
        waterfall.append({"rule": c, "removed_clips": int(removed.sum()), "clips_left": int(left.sum()),
                          "patients_left": int(df.patient_id[left].nunique())})
    cands = df[left].copy()
    cands["ef_clip"] = cands.view.isin(ef_views) & cands.ef.notna()
    with_ef = set(cands.patient_id[cands.ef_clip])
    cands = cands[cands.patient_id.isin(with_ef)]
    waterfall.append({"rule": "patient_without_ef_clip", "removed_clips": int(left.sum() - len(cands)),
                      "clips_left": int(len(cands)), "patients_left": int(cands.patient_id.nunique())})

    chosen, missing_files = select(cands, ef_views, args.clips, args.clips_per_patient, args.seed)
    if len(chosen) < args.clips:
        print(f"[monitor] only {len(chosen)} clips available (asked {args.clips}).")
    patients = sorted(chosen.patient_id.unique(), key=lambda p: key(args.seed, "split", p))
    half = int(math.ceil(len(patients) / 2))
    split_of = {p: ("fit" if i < half else "score") for i, p in enumerate(patients)}
    chosen = chosen.assign(probe_split=chosen.patient_id.map(split_of),
                           _k=[key(args.seed, "order", p) for p in chosen.video_path])
    chosen = chosen.sort_values("_k", kind="mergesort").drop(columns="_k").reset_index(drop=True)
    labels = pd.DataFrame({"path": chosen.video_path, "split": chosen.probe_split,
                           "ef": chosen.ef.where(chosen.view.isin(ef_views)).map(
                               lambda v: "" if pd.isna(v) else f"{float(v):g}"),
                           "view": chosen.view, "patient_id": chosen.patient_id})

    # Guards on the result (cannot fail by construction; checked because a leak would void the evaluation).
    if not chosen.patient_id.isin(archive_train).all() or chosen.split.str.lower().ne(args.train_label.lower()).any():
        raise SystemExit("Internal error: a non-train patient reached the monitor set.")
    if (chosen.patient_id.isin(excluded) | chosen.study_id.isin(excluded_studies)).any():
        raise SystemExit("Internal error: an excluded patient reached the monitor set.")

    tmp = f"{out}.partial-{os.getpid()}"
    os.makedirs(tmp)
    try:
        paths = {name: os.path.join(tmp, name) for name in (CLIPS_FILE, LABELS_FILE, PATIENTS_FILE)}
        chosen[["video_path"]].assign(label=0).to_csv(paths[CLIPS_FILE], sep=" ", header=False, index=False)
        labels.to_csv(paths[LABELS_FILE], index=False)
        pd.DataFrame({"patient_id": sorted(chosen.patient_id.unique())}).to_csv(paths[PATIENTS_FILE], index=False)
        check = validate(paths[CLIPS_FILE], paths[LABELS_FILE], args.exclusion, study_map)
        counts = {
            "candidates": {"clips": int(len(cands)), "patients": int(cands.patient_id.nunique())},
            "missing_files_skipped": int(missing_files),
            "clips": int(len(chosen)), "patients": len(patients),
            "clips_per_patient": counts_of(chosen.groupby("patient_id").size()),
            "patients_per_split": counts_of(pd.Series(list(split_of.values()))),
            "ef_clips_per_split": counts_of(labels.split[labels.ef.ne("")]),
            "views_per_split": {s: counts_of(labels.view[labels.split == s]) for s in ("fit", "score")},
            "ef_per_split": {s: _describe(pd.to_numeric(labels.ef[(labels.split == s) & labels.ef.ne("")]))
                             for s in ("fit", "score")},
        }
        if "acq_category" in pd.read_csv(args.videos, nrows=0).columns:
            acq = read_csv(args.videos, ["video_path", "acq_category"]).set_index("video_path").acq_category
            counts["acq_category"] = counts_of(chosen.video_path.map(acq).fillna("<missing>"))
        outputs = {name: {"sha256": sha256(p)} for name, p in paths.items()}
        manifest = {
            "created_utc": now(), "stage": STAGE_VERSION, "command": sys.argv, "git_commit": git_commit(),
            "code_sha256": {"data/build_pretrain_monitor.py": sha256(os.path.abspath(__file__))},
            "inputs": inputs,
            "parameters": {"seed": args.seed, "clips": args.clips, "clips_per_patient": args.clips_per_patient,
                           "ef_views": ef_views, "exclude_views": exclude_views, "max_year": args.max_year,
                           "train_label": args.train_label, "existence_check": "regular non-empty file",
                           "view_parents": bool(args.view_parents)},
            "waterfall": waterfall, "counts": counts, "monitor_check": check, "outputs": outputs,
        }
        with open(os.path.join(tmp, MANIFEST_FILE), "w") as f:
            json.dump(manifest, f, indent=2, default=str)
        if os.path.exists(out):
            raise SystemExit(f"--out {out} appeared during the build; the build is left in {tmp}.")
        os.rename(tmp, out)
    except BaseException:
        if os.path.isdir(tmp) and not os.path.exists(out):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"[monitor] {counts['clips']} clips, {counts['patients']} patients "
          f"({counts['patients_per_split']}), EF clips {counts['ef_clips_per_split']} -> {out}")
    return manifest


def _describe(values):
    if not len(values):
        return {}
    return {"n": int(len(values)), "mean": round(float(values.mean()), 2), "std": round(float(values.std()), 2),
            "min": float(values.min()), "max": float(values.max())}


def validate(clips, labels, exclusion, study_map):
    """The monitor's own checks on the written files (what the trainer runs at start), counts only."""
    from app.vjepa_2_1.monitor import MonitorConfig, MonitorLabels, read_clip_paths

    cfg = MonitorConfig.from_config({"enabled": True, "clips": clips, "labels": labels})
    paths = read_clip_paths(cfg.clips)
    parsed = MonitorLabels(cfg.labels, paths)
    overlap = exclusion_check.assert_no_excluded_patients(clips, exclusion, study_map=study_map or False)
    return {"clips": len(paths), "labels": parsed.counts(), "view_classes": len(parsed.view_classes),
            "overlap_excluded_rows": overlap["excluded_rows"], "overlap_unresolved_rows": overlap["unresolved_rows"]}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--videos", required=True, help="per-clip table: patient_id, study_id, split, view, video_path")
    p.add_argument("--targets", required=True, help="per-study table with study_id and the EF column")
    p.add_argument("--ef-column", default="lvef", help="EF column of --targets (default lvef, visual LVEF)")
    p.add_argument("--patient-splits", required=True, help="archive patient split table (patient_id, split)")
    p.add_argument("--patient-column", default="patient_id")
    p.add_argument("--split-column", default="split")
    p.add_argument("--train-label", default="train")
    p.add_argument("--exclusion", required=True, help="frozen exclusion_patients.csv (data/build_pretrain_exclusion.py)")
    p.add_argument("--study-map", help="study_id,patient_id CSV (default: study_patient_map.csv beside --exclusion; "
                                       "'' for none)")
    p.add_argument("--views", help="new view labels (video_path + --views-column) replacing the table's view")
    p.add_argument("--views-column", default="view")
    p.add_argument("--view-parents", action="store_true",
                   help="merge every view label to its parent class (the 20 classes s5 is deployed at)")
    p.add_argument("--drop-list", action="append", help="name=csv with an avi_path or video_path column")
    p.add_argument("--max-year", type=int, help="drop clips whose year folder is after this (e.g. 2024)")
    p.add_argument("--ef-views", default="A4C,A2C", help="views that carry the study EF (comma separated)")
    p.add_argument("--exclude-views", default="OTHER", help="views never used (comma separated)")
    p.add_argument("--clips", type=int, default=4096)
    p.add_argument("--clips-per-patient", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    build(parse_args(argv))


if __name__ == "__main__":
    main()
