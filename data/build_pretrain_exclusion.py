# data/build_pretrain_exclusion.py

"""Build the frozen list of patients that pretraining must never see.

Every patient of every evaluation set (validation and test splits, temporal tests) is listed, so a
pretraining manifest can drop all of their studies, earlier and later ones included, and the trainer can
refuse a manifest that still holds one (`src/datasets/utils/exclusion_check.py`).

The sources are listed in a small YAML file (kept with the list, outside the repository):

    study_maps:                      # study -> patient tables: resolve sources that name only a study,
      - path: <metadata index>       # and written out as study_patient_map.csv for the load-time check
        patient_column: patient_id   # or path_column (+ path_depth): the patient folder of a video path
        study_column: study_uid
    sources:
      - label: archive               # split table: rows whose split is held
        path: <splits>/patient_splits.csv
        split_column: split          # default `split`
        held: [val, test]            # or `all` (every row, e.g. a list of test patients)
        patient_column: patient_id   # or study_column (resolved with the study maps)
                                     # or path_column (+ path_depth, default 3: <root>/<year>/<patient>/<study>/<file>)
      - label: year2025              # temporal rule: every patient with a study in or after min_year
        kind: temporal
        path: <metadata index>
        patient_column: patient_id   # or path_column (+ path_depth)
        year_column: year            # or date_column (YYYYMMDD or ISO; the year is its first 4 digits)
        min_year: 2025
      - label: mp4_2025              # every sub-folder of a folder is a patient (a year folder of the video tree)
        kind: folders
        path: <video root>/2025

Each source may set `max_unresolved` (default 0): held rows whose patient cannot be found stop the build.

Outputs, in `<out-root>/<version>/` (refused inside the repository; an existing version is never rewritten,
give a new `--version` instead):

- `exclusion_patients.csv`: `patient_id` (normalised, sorted), `sources` (`label:split` reasons, `;`-joined);
- `study_patient_map.csv`: `study_id`, `patient_id` for every pair the study maps and the sources know;
- `MANIFEST.json`: command, git commit, config, each input's path, size and sha256, counts per source, the
  normalisation rule and the sha256 of each output.

Patient ids are normalised with `src.datasets.utils.exclusion_check.normalize_patient`: text, surrounding
spaces and literal quotes removed, `123.0` -> `123`, zeros at the front removed; empty, all-zero or
placeholder ids (NA, NULL, UNKNOWN, INCONNU, ...) are missing. The files hold identifiers: keep them private.

Example:
    python data/build_pretrain_exclusion.py --config <private>/exclusion_sources.yaml \\
        --out-root <private>/exclusion --version v1
"""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.datasets.utils.exclusion_check import (  # noqa: E402
    MANIFEST_FILE,
    PATIENTS_FILE,
    STUDY_MAP_FILE,
    normalize_patient,
    normalize_study,
    sha256_file,
)

KINDS = ("split_table", "temporal", "folders")
NORMALISATION = ("patient_id: text; surrounding whitespace and literal quotes (' \") stripped; '<digits>.0' -> "
                 "'<digits>'; leading zeros stripped; empty, all-zero/punctuation or placeholder "
                 "(INCONNU, N/A, NA, NAN, NONE, NULL, UNKNOWN, <NA>) -> missing. study_id: whitespace and quotes "
                 "stripped.")


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict) or not isinstance(config.get("sources"), list) or not config["sources"]:
        raise SystemExit(f"{path}: needs a non-empty `sources` list.")
    maps = config.get("study_maps") or []
    for m in maps:
        if not isinstance(m, dict) or not m.get("path") or not m.get("study_column") \
                or not (m.get("patient_column") or m.get("path_column")):
            raise SystemExit(f"{path}: every study map needs path, study_column and patient_column or path_column.")
    labels = set()
    for s in config["sources"]:
        if not isinstance(s, dict):
            raise SystemExit(f"{path}: every source is a mapping.")
        label, kind = s.get("label"), s.get("kind", "split_table")
        if not label or any(c in str(label) for c in ":;"):
            raise SystemExit(f"{path}: source label {label!r} must be non-empty, without ':' or ';'.")
        if label in labels:
            raise SystemExit(f"{path}: source label {label!r} is repeated.")
        labels.add(label)
        if kind not in KINDS:
            raise SystemExit(f"{path}: source {label}: kind {kind!r} is not one of {KINDS}.")
        if not s.get("path"):
            raise SystemExit(f"{path}: source {label} needs `path`.")
        if kind == "split_table":
            held = s.get("held")
            if held != "all" and not (isinstance(held, list) and held):
                raise SystemExit(f"{path}: source {label}: `held` must be a list of splits or `all`.")
            if isinstance(held, list) and "train" in held:
                raise SystemExit(f"{path}: source {label}: `train` cannot be a held split.")
            ways = [k for k in ("patient_column", "study_column", "path_column") if s.get(k)]
            if not ways:
                raise SystemExit(f"{path}: source {label} needs patient_column, study_column or path_column.")
            if s.get("study_column") and not s.get("patient_column") and not s.get("path_column") and not maps:
                raise SystemExit(f"{path}: source {label} names only studies: give `study_maps`.")
        if kind == "temporal":
            if not (s.get("patient_column") or s.get("path_column")) or not (s.get("year_column") or s.get("date_column")):
                raise SystemExit(f"{path}: temporal source {label} needs patient_column or path_column, and "
                                 "year_column or date_column.")
            if not isinstance(s.get("min_year"), int):
                raise SystemExit(f"{path}: temporal source {label} needs an integer `min_year`.")
    return config


# --------------------------------------------------------------------------- #
#  Reading
# --------------------------------------------------------------------------- #


def read_table(path, columns):
    columns = list(dict.fromkeys(c for c in columns if c))
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns).astype("string")
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, na_values=[""]).astype("string")


def folder_at(paths, depth):
    """The part `depth` places from the end of `/`-separated paths (3: patient of <root>/<y>/<patient>/<study>/<f>).
    Plain Python: much faster than pandas string splitting on millions of paths."""
    out = []
    for p in paths.tolist() if hasattr(paths, "tolist") else paths:
        parts = p.rstrip("/").rsplit("/", depth) if isinstance(p, str) else ()
        out.append(parts[-depth] if len(parts) >= depth else None)
    return pd.Series(out, dtype="string")


def resolve_patients(table, spec):
    """(patient Series, counts by way found): `patient_column`, then the `path_column` folder for rows still
    without one (`path_depth` from the end, default 3)."""
    patient = pd.Series(pd.NA, index=table.index, dtype="string")
    how = {}
    if spec.get("patient_column"):
        patient = normalize_patient(table[spec["patient_column"]])
        how["patient_column"] = int(patient.notna().sum())
    if spec.get("path_column"):
        from_path = normalize_patient(folder_at(table[spec["path_column"]], int(spec.get("path_depth", 3))))
        fill = patient.isna() & from_path.notna()
        patient = patient.where(~fill, from_path)
        how["path_column"] = int(fill.sum())
    return patient, how


def load_study_maps(maps):
    frames = []
    for m in maps:
        t = read_table(m["path"], [m.get("patient_column"), m.get("path_column"), m["study_column"]])
        t = t.drop_duplicates().reset_index(drop=True)
        patient, _ = resolve_patients(t, m)
        frames.append(pd.DataFrame({"study": normalize_study(t[m["study_column"]]), "patient": patient})
                      .dropna().drop_duplicates())
    if not frames:
        return pd.DataFrame({"study": pd.Series(dtype="string"), "patient": pd.Series(dtype="string")})
    return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)


def split_table_rows(source, pairs):
    """(DataFrame split/patient/study of held rows with every patient a study maps to, info)."""
    split_column = source.get("split_column", "split")
    held = source["held"]
    cols = [source.get("patient_column"), source.get("study_column"), source.get("path_column")]
    t = read_table(source["path"], ([] if held == "all" else [split_column]) + cols)
    split = pd.Series("all", index=t.index, dtype="string") if held == "all" else t[split_column]
    keep = split.notna() if held == "all" else split.isin(held)
    t, split = t[keep].reset_index(drop=True), split[keep].reset_index(drop=True)
    patient, how = resolve_patients(t, source)
    study = normalize_study(t[source["study_column"]]) if source.get("study_column") else \
        pd.Series(pd.NA, index=t.index, dtype="string")
    rows = pd.DataFrame({"split": split, "patient": patient, "study": study})
    # A row known only by its study takes every patient the study maps list for it (normally one).
    need = rows[rows.patient.isna() & rows.study.notna()].drop(columns="patient").reset_index()
    by_map = need.merge(pairs, on="study", how="inner")
    how["study_map"] = int(by_map["index"].nunique())
    resolved = pd.concat([rows[rows.patient.notna()], by_map.drop(columns="index")], ignore_index=True)
    unresolved = int(len(rows) - rows.patient.notna().sum() - by_map["index"].nunique())
    info = {"held": held, "held_rows": int(len(rows)), "patient_found_by": how, "unresolved_rows": unresolved,
            "per_split": {str(s): {"patients": int(r.patient.nunique()),
                                   "studies_named": int(r.study.dropna().nunique())}
                          for s, r in resolved.groupby("split")}}
    return resolved, info


def temporal_rows(source, pairs):
    """Patients with any study dated in or after `min_year`. Listing the patient excludes all of their
    studies, earlier ones included; the info counts those earlier studies (from this table)."""
    col = source.get("year_column") or source.get("date_column")
    cols = [source.get("patient_column"), source.get("path_column"), col, source.get("study_column")]
    t = read_table(source["path"], cols).drop_duplicates().reset_index(drop=True)
    year = pd.to_numeric(t[col].str.strip().str.strip("'\"").str[:4], errors="coerce")
    patient, how = resolve_patients(t, source)
    late = (year >= source["min_year"]).fillna(False)
    patients = sorted(set(patient[late].dropna()))
    unresolved = int((late & patient.isna()).sum())
    info = {"min_year": source["min_year"], "distinct_rows": int(len(t)), "rows_in_or_after": int(late.sum()),
            "unparsed_year_rows": int(year.isna().sum()), "patient_found_by": how, "unresolved_rows": unresolved,
            "patients": len(patients)}
    if source.get("study_column"):
        study = normalize_study(t[source["study_column"]])
        of = patient.isin(set(patients))
        info["studies_of_these_patients"] = int(study[of].nunique())
        info["studies_before_min_year"] = int(study[of & (year < source["min_year"]).fillna(False)].nunique())
    frame = pd.DataFrame({"split": f"from_{source['min_year']}", "patient": patients, "study": pd.NA})
    return frame.astype("string"), info


def folder_rows(source):
    names = sorted(e.name for e in os.scandir(source["path"]) if e.is_dir())
    patients = normalize_patient(names)
    info = {"folders": len(names), "patients": int(patients.nunique()), "unresolved_rows": int(patients.isna().sum()),
            "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}
    return pd.DataFrame({"split": "folder", "patient": patients.dropna(), "study": pd.NA}).astype("string"), info


# --------------------------------------------------------------------------- #
#  Build
# --------------------------------------------------------------------------- #


def describe_input(path):
    if os.path.isdir(path):
        return {"path": os.path.abspath(path), "type": "folder"}
    return {"path": os.path.abspath(path), "type": "file", "bytes": os.path.getsize(path), "sha256": sha256_file(path)}


def build(config):
    """(patients table, study map table, info). Pure: reads the inputs, writes nothing."""
    pairs = load_study_maps(config.get("study_maps") or [])
    reasons, info, extra_pairs = {}, {"sources": {}, "study_maps": []}, []
    for m in config.get("study_maps") or []:
        info["study_maps"].append({**describe_input(m["path"]),
                                   **{k: m[k] for k in ("patient_column", "path_column", "study_column") if m.get(k)}})
    for source in config["sources"]:
        kind = source.get("kind", "split_table")
        if kind == "split_table":
            rows, source_info = split_table_rows(source, pairs)
            extra_pairs.append(rows.loc[rows.study.notna(), ["study", "patient"]])
        elif kind == "temporal":
            rows, source_info = temporal_rows(source, pairs)
        else:
            rows, source_info = folder_rows(source)
        allowed = int(source.get("max_unresolved", 0))
        if source_info["unresolved_rows"] > allowed:
            raise SystemExit(f"source {source['label']}: {source_info['unresolved_rows']} held rows have no patient "
                             f"(allowed {allowed}). Fix the column, add a study map, or set max_unresolved.")
        for split, r in rows.groupby("split"):
            reason = f"{source['label']}:{split}"
            for p in r.patient.dropna().unique():
                reasons.setdefault(p, set()).add(reason)
        source_info.update(kind=kind, input=describe_input(source["path"]), patients=int(rows.patient.nunique()))
        info["sources"][source["label"]] = source_info

    patients = pd.DataFrame({"patient_id": sorted(reasons, key=lambda p: (len(p), p))})
    patients["sources"] = [";".join(sorted(reasons[p])) for p in patients.patient_id]
    all_pairs = pd.concat([pairs] + extra_pairs, ignore_index=True).dropna().drop_duplicates()
    study_map = (all_pairs.rename(columns={"study": "study_id", "patient": "patient_id"})
                 .sort_values(["study_id", "patient_id"]).reset_index(drop=True))[["study_id", "patient_id"]]
    listed = set(patients.patient_id)
    of_listed = study_map[study_map.patient_id.isin(listed)]
    two = study_map.groupby("study_id").patient_id.nunique()
    by_reason = pd.Series([r for rs in reasons.values() for r in rs]).value_counts().sort_index()
    info["totals"] = {"patients": len(patients), "known_studies_of_listed_patients": int(of_listed.study_id.nunique()),
                      "study_map_pairs": int(len(study_map)), "studies_under_two_patients": int((two > 1).sum()),
                      "patients_by_reason": {k: int(v) for k, v in by_reason.items()}}
    return patients, study_map, info


def git_commit():
    try:
        head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True, check=True)
        return {"commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def ensure_outside_repo(path):
    root, target = os.path.realpath(REPO), os.path.realpath(path)
    if os.path.commonpath([root, target]) == root:
        raise SystemExit(f"--out-root {path} is inside the code repository: the list holds patient identifiers.")


def write_frozen(patients, study_map, info, config, out_root, version, argv):
    """Write `<out_root>/<version>/` through a temporary folder; refuse an existing version."""
    ensure_outside_repo(out_root)
    if not version or any(c in version for c in "/\\") or version.startswith("."):
        raise SystemExit(f"--version {version!r} must be a plain folder name.")
    final = os.path.join(out_root, version)
    if os.path.lexists(final):
        raise SystemExit(f"{final} exists: a frozen exclusion list is never rewritten. Give a new --version.")
    os.makedirs(out_root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".{version}.", dir=out_root)
    try:
        outputs = {}
        for name, table in ((PATIENTS_FILE, patients), (STUDY_MAP_FILE, study_map)):
            path = os.path.join(tmp, name)
            table.to_csv(path, index=False, lineterminator="\n")
            outputs[name] = {"rows": int(len(table)), "sha256": sha256_file(path)}
        manifest = {
            "version": version,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "command": [os.path.basename(sys.executable)] + list(argv),
            "code": git_commit(),
            "normalisation": NORMALISATION,
            "config": config,
            **info,
            "outputs": outputs,
        }
        with open(os.path.join(tmp, MANIFEST_FILE), "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=False, default=str)
        for name in os.listdir(tmp):
            os.chmod(os.path.join(tmp, name), 0o444)
        os.rename(tmp, final)  # fails if another build created the version meanwhile
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final, manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML list of sources (see above).")
    p.add_argument("--out-root", required=True, help="Folder holding the versions; outside this repository.")
    p.add_argument("--version", required=True, help="New version name, e.g. v1; an existing one is refused.")
    return p.parse_args(argv)


def main(argv=None):
    argv = sys.argv if argv is None else ["build_pretrain_exclusion.py"] + list(argv)
    args = parse_args(argv[1:])
    ensure_outside_repo(args.out_root)
    if os.path.lexists(os.path.join(args.out_root, args.version)):
        raise SystemExit(f"{os.path.join(args.out_root, args.version)} exists: a frozen exclusion list is never "
                         "rewritten. Give a new --version.")
    config = load_config(args.config)
    patients, study_map, info = build(config)
    info["config_file"] = describe_input(args.config)
    final, manifest = write_frozen(patients, study_map, info, config, args.out_root, args.version, argv)
    print(f"[write] {final}: {len(patients)} patients (sha256 {manifest['outputs'][PATIENTS_FILE]['sha256'][:12]}), "
          f"{len(study_map)} study-patient pairs.")
    for label, s in info["sources"].items():
        print(f"        {label}: {s['patients']} patients")
    return final


if __name__ == "__main__":
    main()
