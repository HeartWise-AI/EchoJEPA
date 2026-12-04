# data/retrain_stills.py

"""Encoder-retrain stills: the de-identified Doppler/measurement stills that join the video clips in pretraining.

The still table is the RADAR still manifest (`stills.csv`: one row per still PNG with `still_id`, `png_path`,
`manufacturer`, `year`, ...). Its PNGs are de-identified in place. This stage keeps the stills that are safe and
belong to the video pretraining set, and writes them as a `VideoDataset` manifest. It removes, in order and with
a reason per still:

    path_layout       a path that is not `<root>/<year>/<patient>/<study>/<file>.png|jpg|jpeg` (the layout the
                      trainer's exclusion check maps to a patient), holds whitespace, or whose year folder differs
                      from the `year` column
    year              year after --max-year (default 2024; 2025 is the temporal test and is never allowed)
    vendor            a manufacturer outside the allow-list (the private vendor policy read by
                      src/datasets/utils/stills_check.py: vendors that passed the per-vendor stills PHI OCR check;
                      any other name, an empty one included, is excluded)
    flagged           every still an OCR PHI sample flagged (--flagged OCR folders: `flagged_ids.csv`, plus every
                      `ocr_*.parquet` row whose status is not clean)
    not_train         the patient (the path's patient folder) is not in the train split of --patient-splits (the
                      archive patient split; the still table's own `split` column is not used)
    excluded_patient  a patient of the frozen exclusion list, or a study of one (its study map), as in
                      data/retrain_manifests.py
    drop_patients:<n> every still of the patients of a list (--drop-patients name=csv: the monitor patients)
    no_video_study    a study with no clip in --video-manifest (the built video training manifest), so that
                      stills come from the same studies (and so exam type, split and filters) as the clips

The folder is then checked with the trainer's own checks (exclusion_check.assert_no_excluded_patients and
stills_check.verify_stills_dir) before it is published; a failure leaves nothing behind. Outputs (private,
mode 700): `stills.csv`, `stills_kept.parquet`, `stills_decisions.parquet` (every input still, its decision and
reasons), `flagged_ids.csv` and `MANIFEST.json` (inputs and sha256, vendor policy, waterfall, counts, outputs).

    python data/retrain_stills.py build --stills <radar stills>/stills.csv \\
        --patient-splits <archive>/splits/patient_splits.csv --exclusion <exclusion>/v1/exclusion_patients.csv \\
        --drop-patients monitor=<monitor>/v1/monitor_patients.csv --video-manifest <retrain>/manifests_v1/train.csv \\
        --flagged <ocr check 1> --flagged <ocr check 2> --out <retrain>/stills_v1
    python data/retrain_stills.py verify --manifest <retrain>/stills_v1/stills.csv \\
        --exclusion <exclusion>/v1/exclusion_patients.csv
    python data/retrain_stills.py snippet --stills-manifest <retrain>/stills_v1/stills.csv --share 0.1 \\
        --video-manifest <retrain>/manifests_v1/train.csv --frames 16 --out <retrain>/stills_v1/snippet_16f.yaml

`snippet` writes the `data:` keys of a mixed run: `datasets`, `datasets_weights` (the stills manifest gets
`--share` of the weight; with --video-snippet the view-family weights share the rest in their proportions),
`dataset_fpcs` and `stills` (the section the trainer checks). By default a still is a static clip as long as the
video clips (v2); `--still-frames 2` (the tubelet size) makes it a 2-frame clip of one tubelet, with its own
`dataset_fpcs` entry and `stills.frames: 2` (encoder v3, docs/encoder_v3.md).
"""

import argparse
import datetime
import glob
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_manifests import REPO_ROOT, ensure_outside_repo, git_commit, sha256  # noqa: E402

if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
from src.datasets.utils import exclusion_check, stills_check  # noqa: E402

STILL_COLUMNS = ("still_id", "png_path", "manufacturer", "year")
OPTIONAL_COLUMNS = ("study_id", "mode", "still_type", "split")
# <root>/<year>/<patient>/<study>/<file>.<image extension>: the study folder as the trainer's exclusion check reads it.
LAYOUT = re.compile(exclusion_check.STUDY_FOLDER_LAYOUT + r"/[^/\s]+\.(?:png|jpg|jpeg)$", re.IGNORECASE)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def private_dir(path):
    os.makedirs(path, mode=0o700)
    os.chmod(path, 0o700)
    return path


def read_still_table(path):
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in STILL_COLUMNS if c not in header]
    if missing:
        raise SystemExit(f"--stills is missing columns {missing}.")
    use = [c for c in (*STILL_COLUMNS, *OPTIONAL_COLUMNS) if c in header]
    table = pd.read_csv(path, usecols=use, dtype=str, keep_default_na=False)
    if table.still_id.duplicated().any():
        raise SystemExit(f"--stills has {int(table.still_id.duplicated().sum())} repeated still ids.")
    if table.png_path.duplicated().any():
        raise SystemExit(f"--stills has {int(table.png_path.duplicated().sum())} repeated PNG paths.")
    return table.rename(columns={"split": "table_split"})


def read_flagged(folders, still_ids):
    """(union of flagged still ids, per-folder record). A folder needs `flagged_ids.csv`; each `ocr_*.parquet` in it
    adds the stills whose status is not clean (an OCR error included). Every flagged id must be a still of --stills:
    an id from another table would remove nothing while looking like a check."""
    union, record = set(), {}
    for folder in folders:
        label = os.path.basename(os.path.normpath(folder))
        ids_path = os.path.join(folder, "flagged_ids.csv")
        if not os.path.isfile(ids_path):
            raise SystemExit(f"--flagged {label}: no flagged_ids.csv.")
        listed = set(pd.read_csv(ids_path, dtype=str, keep_default_na=False).still_id)
        info = {"path": os.path.abspath(folder), "flagged_ids_sha256": sha256(ids_path), "listed": len(listed),
                "ocr_tables": {}}
        from_ocr = set()
        for table in sorted(glob.glob(os.path.join(folder, "ocr_*.parquet"))):
            ocr = pd.read_parquet(table, columns=["key", "status"])
            bad = set(ocr.key[ocr.status.ne("clean")].astype(str))
            from_ocr |= bad
            info["ocr_tables"][os.path.basename(table)] = {"sha256": sha256(table), "rows": int(len(ocr)),
                                                           "not_clean": len(bad)}
        summary = os.path.join(folder, "sample_summary.json")
        if os.path.isfile(summary):
            with open(summary) as f:
                info["sample_stills_sha256"] = json.load(f).get("stills_sha256")
        ids = listed | from_ocr
        info.update(ocr_not_clean_not_listed=len(from_ocr - listed), flagged=len(ids))
        unknown = ids - still_ids
        if unknown:
            raise SystemExit(f"--flagged {label}: {len(unknown)} flagged ids are not stills of --stills (another "
                             "still table?).")
        union |= ids
        record[label] = info
    return union, record


def video_study_dirs(path):
    """The folders (`<root>/<year>/<patient>/<study>`) of the rows of a `<path> <label>` manifest."""
    return {p.rpartition("/")[0] for p in stills_check.manifest_paths(path)}


def build(args):
    ensure_outside_repo(args.out, "--out")
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        raise SystemExit(f"--out {out} exists: builds are never overwritten, choose a new folder.")
    if args.max_year >= stills_check.FIRST_HELD_OUT_YEAR:
        raise SystemExit(f"--max-year {args.max_year}: {stills_check.FIRST_HELD_OUT_YEAR} and later are held out.")
    if args.splits != ["train"]:
        raise SystemExit("--splits: pretraining takes the train split only.")
    if not args.flagged:
        raise SystemExit("--flagged: give the OCR PHI check folders; every flagged still must be removed.")
    try:
        vendor_policy = stills_check.load_vendor_policy()
        allowed = stills_check.resolve_vendors(args.vendors, include_small_sample=args.include_small_sample_vendors,
                                               policy=vendor_policy)
    except stills_check.StillsCheckError as e:
        raise SystemExit(f"--vendors: {e}")
    os.umask(0o077)

    inputs = {}

    def record(name, path, rows=None, **extra):
        inputs[name] = {"path": os.path.abspath(path), "sha256": sha256(path), **extra}
        if rows is not None:
            inputs[name]["rows"] = int(rows)

    table = read_still_table(args.stills)
    record("stills", args.stills, len(table))
    try:
        excluded, _, _ = exclusion_check.load_excluded_patients(args.exclusion)
    except exclusion_check.ExcludedPatientsError as e:
        raise SystemExit(f"--exclusion: {e}")
    if not excluded:
        raise SystemExit("--exclusion lists no patient: refusing to build without exclusions.")
    study_map = args.study_map
    if study_map is None:
        beside = os.path.join(os.path.dirname(os.path.abspath(args.exclusion)), exclusion_check.STUDY_MAP_FILE)
        study_map = beside if os.path.exists(beside) else ""
    excluded_studies = set()
    if study_map:
        pairs = exclusion_check.load_study_map(study_map)
        excluded_studies = set(pairs.loc[pairs.patient.isin(excluded), "study"])
        record("study_map", study_map, excluded_studies=len(excluded_studies))
    record("exclusion", args.exclusion, patients=len(excluded))

    splits = pd.read_csv(args.patient_splits, dtype=str, keep_default_na=False, usecols=["patient_id", "split"])
    splits["patient_id"] = exclusion_check.normalize_patient(splits.patient_id)
    splits = splits.dropna(subset=["patient_id"])
    if splits.patient_id.duplicated().any():
        raise SystemExit("--patient-splits has a patient twice.")
    record("patient_splits", args.patient_splits, len(splits))
    record("video_manifest", args.video_manifest)
    video_dirs = video_study_dirs(args.video_manifest)
    inputs["video_manifest"]["study_folders"] = len(video_dirs)

    # Path layout: the patient and study are the path's folders, as the trainer's check reads them.
    match = table.png_path.str.extract(LAYOUT)
    match.columns = ["path_year", "patient_folder", "study_folder"]
    table["patient_id"] = exclusion_check.normalize_patient(match.patient_folder)
    table["study_folder"] = exclusion_check.normalize_study(match.study_folder)
    table["study_dir"] = table.png_path.str.rpartition("/")[0]
    table["year_num"] = pd.to_numeric(table.year, errors="coerce")
    table["archive_split"] = table.patient_id.map(splits.set_index("patient_id").split).fillna("")
    flagged, flagged_record = read_flagged(args.flagged, set(table.still_id))

    reasons = pd.DataFrame(index=table.index)
    reasons["path_layout"] = (match.path_year.isna() | table.patient_id.isna() | table.study_folder.isna()
                              | match.path_year.ne(table.year))
    reasons["year"] = table.year_num.isna() | (table.year_num > args.max_year)
    reasons["vendor"] = ~table.manufacturer.isin(allowed)
    reasons["flagged"] = table.still_id.isin(flagged)
    reasons["not_train"] = ~table.archive_split.isin(args.splits)
    reasons["excluded_patient"] = table.patient_id.isin(excluded) | table.study_folder.isin(excluded_studies)
    drop_record = {}
    for item in args.drop_patients or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--drop-patients {item!r}: expected name=path.")
        ids = set(exclusion_check.normalize_patient(
            pd.read_csv(path, dtype=str, keep_default_na=False).patient_id).dropna())
        hit = table.patient_id.isin(ids)
        drop_record[name] = {"path": os.path.abspath(path), "sha256": sha256(path), "patients": len(ids),
                             "patients_in_stills": int(table.patient_id[hit].nunique())}
        reasons[f"drop_patients:{name}"] = hit
    reasons["no_video_study"] = ~table.study_dir.isin(video_dirs)

    order = list(reasons.columns)
    keep = ~reasons.any(axis=1)
    table["keep"] = keep
    table["drop_reason"] = reasons.idxmax(axis=1).where(~keep, "")
    joined = np.full(len(table), "", dtype=object)
    for c in order:
        joined = joined + np.where(reasons[c].to_numpy(), c + ";", "")
    table["reasons"] = pd.Series(joined, index=table.index, dtype=object).str.rstrip(";")
    final = table[keep].sort_values("png_path", kind="mergesort")
    if final.empty:
        raise SystemExit("No still is left: check the inputs (waterfall below is not written).")

    missing = []
    if args.check_exists:
        rng = np.random.default_rng(args.seed)
        picked = final.png_path.to_numpy()[rng.choice(len(final), size=min(args.check_exists, len(final)),
                                                      replace=False)]
        missing = [p for p in picked if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(picked)} sampled kept PNGs do not exist: the still table and the "
                             "files disagree.")

    tmp = f"{out}.partial-{os.getpid()}"
    private_dir(tmp)
    try:
        outputs = {}
        with open(os.path.join(tmp, stills_check.STILLS_CSV), "w") as f:
            for p in final.png_path:
                f.write(f"{p} 0\n")
        kept_cols = ["still_id", "png_path", "patient_id", "study_folder", "year", "manufacturer", "archive_split",
                     *[c for c in ("study_id", "mode", "still_type", "table_split") if c in final]]
        final[kept_cols].rename(columns={"study_folder": "study_id_folder"}).to_parquet(
            os.path.join(tmp, stills_check.KEPT_TABLE), index=False)
        pd.DataFrame({"still_id": sorted(flagged)}).to_csv(os.path.join(tmp, stills_check.FLAGGED_IDS), index=False)
        table[["still_id", "png_path", "manufacturer", "year", "archive_split", "keep", "drop_reason",
               "reasons"]].to_parquet(os.path.join(tmp, "stills_decisions.parquet"), index=False)
        for name in (stills_check.STILLS_CSV, stills_check.KEPT_TABLE, stills_check.FLAGGED_IDS,
                     "stills_decisions.parquet"):
            outputs[name] = {"sha256": sha256(os.path.join(tmp, name))}
        outputs[stills_check.STILLS_CSV]["rows"] = int(len(final))

        waterfall, left = [], pd.Series(True, index=table.index)
        for c in order:
            removed = left & reasons[c]
            left = left & ~reasons[c]
            waterfall.append({"rule": c, "removed": int(removed.sum()), "any": int(reasons[c].sum()),
                              "stills_left": int(left.sum()), "studies_left": int(table.study_dir[left].nunique()),
                              "patients_left": int(table.patient_id[left].nunique())})
        all_vendors = table.manufacturer.value_counts()
        info = {
            "stage": stills_check.STAGE_VERSION, "created_utc": now(), "command": sys.argv,
            "git_commit": git_commit(),
            "code_sha256": {"data/retrain_stills.py": sha256(os.path.abspath(__file__)),
                            "src/datasets/utils/stills_check.py": sha256(os.path.abspath(stills_check.__file__))},
            "inputs": inputs,
            "vendors": {
                "allowed": allowed,
                "policy_sha256": vendor_policy["sha256"],
                "small_sample_vendors_included": bool(args.include_small_sample_vendors),
                "excluded_in_table": {str(v if v else "<empty>"): int(n) for v, n in all_vendors.items()
                                      if v not in allowed},
                "rule": "allowed = passed the per-vendor stills PHI OCR check; every other manufacturer is excluded",
            },
            "flagged": {"folders": flagged_record, "union": len(flagged),
                        "in_table": int(table.still_id.isin(flagged).sum())},
            "drop_patients": drop_record,
            "rules": {"order": order, "max_year": args.max_year, "splits": args.splits,
                      "patient": "path folder <root>/<year>/<patient>/<study>/<file>, normalised as exclusion_check",
                      "video_study": "the still's folder holds at least one clip of --video-manifest"},
            "waterfall": waterfall,
            "final": {"stills": int(len(final)), "studies": int(final.study_dir.nunique()),
                      "patients": int(final.patient_id.nunique()),
                      "by_vendor": {str(k): int(v) for k, v in final.manufacturer.value_counts().sort_index().items()},
                      "by_year": {str(k): int(v) for k, v in final.year.value_counts().sort_index().items()},
                      **({"by_still_type": {str(k or "<empty>"): int(v) for k, v in
                                            final.still_type.value_counts().items()}} if "still_type" in final else {})},
            "exists_check": {"sampled": int(min(args.check_exists, len(final))), "missing": len(missing),
                             "seed": args.seed},
            "outputs": outputs,
        }
        with open(os.path.join(tmp, stills_check.MANIFEST_FILE), "w") as f:
            json.dump(info, f, indent=2, default=str)
        # The trainer's own checks on the files as written, then publish.
        try:
            overlap = exclusion_check.assert_no_excluded_patients(
                [os.path.join(tmp, stills_check.STILLS_CSV)], args.exclusion, study_map=study_map or False)
            verified = stills_check.verify_stills_dir(os.path.join(tmp, stills_check.STILLS_CSV),
                                                      exclusion_csv=args.exclusion)
        except (exclusion_check.ExcludedPatientsError, stills_check.StillsCheckError) as e:
            raise SystemExit(f"The checks refused the new stills manifest: {e}")
        with open(os.path.join(tmp, "build_checks.json"), "w") as f:
            json.dump({"overlap_check": {k: v for k, v in overlap.items() if k != "manifests"},
                       "verify": {k: v for k, v in verified.items() if k != "manifest"}}, f, indent=2)
        if os.path.exists(out):
            raise SystemExit(f"--out {out} appeared during the build; the build is left in {tmp}.")
        os.rename(tmp, out)
    except BaseException:
        if os.path.isdir(tmp) and not os.path.exists(out):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"[stills] {len(final)} stills, {info['final']['studies']} studies, {info['final']['patients']} patients "
          f"-> {out}")
    for w in waterfall:
        print(f"  {w['rule']:<24} -{w['removed']:>9}  left {w['stills_left']:>9}")
    print(f"[stills] by vendor: {info['final']['by_vendor']}")
    return info


def verify(args):
    try:
        record = stills_check.verify_stills_dir(args.manifest, vendors=args.vendors, exclusion_csv=args.exclusion)
    except stills_check.StillsCheckError as e:
        raise SystemExit(str(e))
    print(json.dumps({k: v for k, v in record.items() if k != "manifest"}, indent=2))
    return record


def snippet(args):
    ensure_outside_repo(args.out, "--out")
    if os.path.exists(args.out):
        raise SystemExit(f"--out {args.out} exists.")
    if not 0 < args.share < 1:
        raise SystemExit("--share must be in (0, 1).")
    if (args.video_manifest is None) == (args.video_snippet is None):
        raise SystemExit("Give --video-manifest (one video manifest) or --video-snippet (view families), not both.")
    stills_manifest = os.path.abspath(args.stills_manifest)
    built = stills_check.verify_stills_dir(stills_manifest)
    if args.video_snippet:
        with open(args.video_snippet) as f:
            video = yaml.safe_load(f)
        datasets, weights, fpcs = list(video["datasets"]), list(video["datasets_weights"]), list(video["dataset_fpcs"])
        if not (len(datasets) == len(weights) == len(fpcs)) or sum(weights) <= 0:
            raise SystemExit("--video-snippet: datasets, datasets_weights and dataset_fpcs must align.")
        if args.frames is not None and args.frames != max(fpcs):
            raise SystemExit(f"--frames {args.frames} differs from the snippet's {max(fpcs)}.")
        total = float(sum(weights))
        weights = [(1 - args.share) * w / total for w in weights]
        frames = max(fpcs)
    else:
        if args.frames is None:
            raise SystemExit("--video-manifest needs --frames.")
        datasets, weights, fpcs, frames = [os.path.abspath(args.video_manifest)], [1 - args.share], [args.frames], \
            args.frames
    still_frames = frames if args.still_frames is None else args.still_frames
    out = {"datasets": [*datasets, stills_manifest], "datasets_weights": [*weights, args.share],
           "dataset_fpcs": [*fpcs, still_frames],
           "stills": {"manifest": stills_manifest, "share": args.share, "vendors": built["vendors_allowed"]}}
    if args.still_frames is not None:
        out["stills"]["frames"] = args.still_frames
    try:
        stills_check.check_stills_config(out)
    except stills_check.StillsCheckError as e:
        raise SystemExit(f"--still-frames: {e}")
    with open(args.out, "x") as f:
        f.write(f"# {stills_check.STAGE_VERSION} snippet: stills share {args.share}, {frames} frames per clip, "
                f"{still_frames} frames per still. "
                "Paste under `data:` (replaces datasets, datasets_weights, dataset_fpcs).\n")
        yaml.safe_dump(out, f, sort_keys=False)
    print(f"[snippet] {len(out['datasets'])} manifests, stills share {args.share} -> {args.out}")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--stills", required=True, help="still table (stills.csv: still_id, png_path, manufacturer, year)")
    b.add_argument("--patient-splits", required=True, help="archive patient split CSV (patient_id, split)")
    b.add_argument("--exclusion", required=True, help="frozen exclusion_patients.csv")
    b.add_argument("--study-map", help="study_id,patient_id CSV (default: the one beside --exclusion; '' for none)")
    b.add_argument("--drop-patients", action="append", help="name=csv with a patient_id column (e.g. monitor=...)")
    b.add_argument("--video-manifest", required=True, help="the video training manifest (train.csv of the build)")
    b.add_argument("--flagged", action="append", help="OCR PHI check folder (flagged_ids.csv, ocr_*.parquet); repeat")
    b.add_argument("--vendors", nargs="+", help="vendor allow-list (default: the passed vendors of the private "
                   f"vendor policy, ${stills_check.VENDOR_POLICY_ENV})")
    b.add_argument("--include-small-sample-vendors", action="store_true",
                   help="also allow the policy's small-sample vendors (0 flags, too few sampled stills)")
    b.add_argument("--max-year", type=int, default=stills_check.FIRST_HELD_OUT_YEAR - 1)
    b.add_argument("--splits", nargs="+", default=["train"])
    b.add_argument("--check-exists", type=int, default=500, help="kept PNGs checked to exist (0: none)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True, help="<stills folder>/stills.csv")
    v.add_argument("--exclusion", help="the exclusion list the trainer will use")
    v.add_argument("--vendors", nargs="+", help="the allow-list the training config names")
    s = sub.add_parser("snippet")
    s.add_argument("--stills-manifest", required=True)
    s.add_argument("--share", type=float, required=True, help="share of the samples drawn from the stills")
    s.add_argument("--video-manifest", help="one video manifest (train.csv)")
    s.add_argument("--video-snippet", help="datasets_snippet_<N>f.yaml of the view families")
    s.add_argument("--frames", type=int, help="frames per clip (required with --video-manifest)")
    s.add_argument("--still-frames", type=int, help="frames per still clip: the tubelet size (2) for one-tubelet "
                   "stills (v3); default: as long as the video clips (v2)")
    s.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return {"build": build, "verify": verify, "snippet": snippet}[args.command](args)


if __name__ == "__main__":
    main()
