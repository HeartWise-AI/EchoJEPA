# src/datasets/utils/exclusion_check.py

"""Refuse a pretraining manifest that holds an evaluation patient.

`data/build_pretrain_exclusion.py` writes a frozen exclusion folder (kept outside the repository):

- `exclusion_patients.csv`: column `patient_id` (normalised, see `normalize_patient`) and `sources`;
- `study_patient_map.csv`: columns `study_id`, `patient_id` for every study the builder's study maps know;
- `MANIFEST.json`: input checksums, counts per source and the sha256 of each output.

`assert_no_excluded_patients` maps every row of a pretraining manifest to its patient and raises
`ExcludedPatientsError` when any row belongs to a listed patient. Messages and the returned record hold
counts only, never identifiers.

How a manifest row is mapped to a patient. Manifest rows are `<video_path> <label>` (the `VideoDataset`
format; `::` is accepted as the separator too). Archive paths are `<root>/<year>/<patient>/<study>/<file>`,
so the patient is the folder `patient_depth` parts from the end of the path (3) and the study the folder
`study_depth` parts from the end (2). With these default depths the patient folder is read only from a path
that follows that layout (`STUDY_FOLDER_LAYOUT`: absolute, a 4-digit year folder); in any other path that
folder is not a patient, so the row has no path patient. When a study map is given, the study folder is also
looked up in it, and a row counts as excluded when EITHER patient is listed. A row with no patient from either
side is unresolved; more than `max_unresolved` unresolved rows is an error (a row that cannot be mapped cannot
be shown to be safe), so a manifest in another layout fails instead of passing with 0 excluded. A study whose
path patient differs from its map patient means the path layout is not the one assumed: an error unless
`allow_layout_mismatch`. A row in the layout whose study the map does not know is resolved by its path patient
(the map may list only the held-out studies); the record counts those rows (`rows_not_in_study_map`).

Identifiers are compared after normalisation: text; surrounding spaces and literal quote characters
(`'`, `"`) removed; a float rendering `123.0` becomes `123`; zeros at the front removed. An id that names
no one (empty, only zeros or punctuation, or a placeholder word such as `NA`, `NULL`, `UNKNOWN`,
`INCONNU`) becomes missing. Study ids lose surrounding spaces and quotes only.
"""

import hashlib
import json
import os
import time
from collections import Counter

import pandas as pd

PLACEHOLDERS = frozenset({"", "INCONNU", "N/A", "NA", "NAN", "NONE", "NULL", "UNKNOWN", "<NA>"})
PATIENTS_FILE = "exclusion_patients.csv"
STUDY_MAP_FILE = "study_patient_map.csv"
MANIFEST_FILE = "MANIFEST.json"
# The study folder of an archive file, `<root>/<year>/<patient>/<study>`: absolute, a 4-digit year folder, no
# whitespace (groups: year, patient, study). data/retrain_stills.py builds its still-path rule from it.
STUDY_FOLDER_LAYOUT = r"^/\S*/(\d{4})/([^/\s]+)/([^/\s]+)"
ARCHIVE_DEPTHS = (3, 2)  # (patient_depth, study_depth) of that layout


class ExcludedPatientsError(ValueError):
    """A training manifest holds rows of excluded patients, or rows that cannot be mapped to a patient."""


# --------------------------------------------------------------------------- #
#  Normalisation
# --------------------------------------------------------------------------- #


def _text(values):
    return pd.Series(list(values), dtype="string").str.strip().str.strip("'\"").str.strip()


def normalize_patient(values):
    """Patient ids as compared (see the module docstring). Returns a `string` Series, missing where no one."""
    ids = _text(values).str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    nobody = ids.isna() | ids.str.fullmatch(r"[\W_0]*").fillna(True) | ids.str.upper().isin(PLACEHOLDERS)
    return ids.str.lstrip("0").mask(nobody)


def normalize_study(values):
    """Study ids (StudyInstanceUIDs) as compared: surrounding spaces and quotes removed; empty becomes missing."""
    ids = _text(values)
    return ids.mask(ids.isna() | ids.str.upper().isin(PLACEHOLDERS))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
#  Loading
# --------------------------------------------------------------------------- #


def _frozen_outputs(exclusion_csv):
    """The `outputs` block of the MANIFEST.json beside the list, or None when there is none."""
    path = os.path.join(os.path.dirname(os.path.abspath(exclusion_csv)), MANIFEST_FILE)
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        manifest = json.load(f)
    return manifest, manifest.get("outputs", {})


def load_excluded_patients(exclusion_csv, expected_sha256=None):
    """(set of normalised patient ids, sha256, MANIFEST.json or None). The list's bytes must match
    `expected_sha256` when given, else the sha256 recorded in the MANIFEST.json beside it when there is one."""
    digest = sha256_file(exclusion_csv)
    manifest, outputs = _frozen_outputs(exclusion_csv)
    recorded = (outputs or {}).get(os.path.basename(exclusion_csv), {}).get("sha256")
    expected = expected_sha256 or recorded
    if expected is not None and digest != expected.strip().lower():
        raise ExcludedPatientsError(
            f"{os.path.basename(exclusion_csv)} has sha256 {digest[:12]}, not the frozen {expected[:12]}: "
            "the list changed after it was frozen.")
    table = pd.read_csv(exclusion_csv, dtype=str, keep_default_na=False)
    if "patient_id" not in table.columns:
        raise ExcludedPatientsError(f"{os.path.basename(exclusion_csv)} has no `patient_id` column.")
    patients = normalize_patient(table["patient_id"])
    if patients.isna().any():
        raise ExcludedPatientsError(f"{os.path.basename(exclusion_csv)} has {int(patients.isna().sum())} empty ids.")
    return frozenset(patients), digest, manifest


def load_study_map(study_map):
    """Study map CSV (`study_id`, `patient_id`) -> DataFrame of normalised (study, patient) pairs."""
    table = pd.read_csv(study_map, dtype=str, keep_default_na=False, usecols=["study_id", "patient_id"])
    pairs = pd.DataFrame({"study": normalize_study(table["study_id"]),
                          "patient": normalize_patient(table["patient_id"])})
    return pairs.dropna().drop_duplicates()


def study_folder_counts(manifest_path):
    """(Counter of video folders -> rows, rows) of a `<path> <label>` manifest (`::` separator accepted).

    Plain Python on purpose: on millions of rows it takes seconds, faster here than pyarrow's regex/split kernels."""
    counts, rows = Counter(), 0
    with open(manifest_path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            path = line.split("::", 1)[0] if "::" in line else line.split(None, 1)[0]
            counts[path.rpartition("/")[0]] += 1
            rows += 1
    return counts, rows


def _folder(dirs, depth_from_file):
    """The folder `depth_from_file` parts from the end of the file path, given the file's folder."""
    parts = dirs.astype("string").str.rstrip("/").str.split("/")
    k = depth_from_file - 1
    return parts.map(lambda p: p[-k] if isinstance(p, list) and len(p) >= k else pd.NA).astype("string")


# --------------------------------------------------------------------------- #
#  Check
# --------------------------------------------------------------------------- #


def assert_no_excluded_patients(manifest_path, exclusion_csv, study_map=None, expected_sha256=None,
                                patient_depth=3, study_depth=2, max_unresolved=0, allow_layout_mismatch=False,
                                logger=None):
    """Raise `ExcludedPatientsError` when a manifest row belongs to a patient on the frozen exclusion list.

    manifest_path: a manifest file, or a list of them (e.g. `data.datasets`).
    exclusion_csv: the frozen `exclusion_patients.csv`.
    study_map: `study_patient_map.csv`; "auto" (or None) takes the one beside the list when it exists,
        False disables the lookup (path folders only).
    expected_sha256: the sha256 the list must have (defaults to the one recorded in its MANIFEST.json).
    Returns a provenance record (counts, sha256 of the list, seconds) to log or store with the run.
    """
    start = time.time()
    manifests = [manifest_path] if isinstance(manifest_path, (str, os.PathLike)) else list(manifest_path)
    excluded, digest, frozen = load_excluded_patients(exclusion_csv, expected_sha256)
    if study_map is None or study_map == "auto":
        beside = os.path.join(os.path.dirname(os.path.abspath(exclusion_csv)), STUDY_MAP_FILE)
        study_map = beside if os.path.exists(beside) else None
    pairs = load_study_map(study_map) if study_map else None

    counts, rows = Counter(), 0
    for path in manifests:
        c, n = study_folder_counts(path)
        counts.update(c)
        rows += n
    dirs = pd.DataFrame({"dir": pd.Series(list(counts.keys()), dtype="string"),
                         "rows": pd.Series(list(counts.values()), dtype="int64")})
    if (patient_depth, study_depth) == ARCHIVE_DEPTHS:
        # Outside the archive layout the folder 3 parts up is not a patient (e.g. `/data/echo/<patient>/<file>`
        # would give `data`): such a row has no path patient, so only the study map can resolve it.
        on_layout = dirs["dir"].str.fullmatch(STUDY_FOLDER_LAYOUT).fillna(False).astype(bool)
    else:  # depths chosen by the caller for its own layout
        on_layout = pd.Series(True, index=dirs.index)
    dirs["path_patient"] = normalize_patient(_folder(dirs["dir"], patient_depth)).where(on_layout)
    dirs["study"] = normalize_study(_folder(dirs["dir"], study_depth))

    excluded_by_map = pd.Series(False, index=dirs.index)
    mapped = pd.Series(False, index=dirs.index)
    mismatch = 0
    if pairs is not None:
        by_study = dirs[["study"]].reset_index().merge(pairs, on="study", how="inner")
        mapped.loc[by_study["index"].unique()] = True
        hit = by_study.loc[by_study["patient"].isin(excluded), "index"].unique()
        excluded_by_map.loc[hit] = True
        index = by_study["index"].reset_index(drop=True)
        path_patient = dirs["path_patient"].reindex(index).reset_index(drop=True)
        same = (path_patient == by_study["patient"].reset_index(drop=True)).fillna(False).astype(bool)
        differ = path_patient.notna().to_numpy() & ~same.to_numpy()
        # A study with two map patients differs from one of them: count studies where none agrees.
        mismatch = len(set(index[differ]) - set(index[same.to_numpy()]))
    excluded_by_path = dirs["path_patient"].isin(excluded).fillna(False)
    excluded_rows = excluded_by_path | excluded_by_map
    unresolved = dirs["path_patient"].isna() & ~mapped

    patients_hit = set(dirs.loc[excluded_by_path, "path_patient"])
    if pairs is not None and excluded_by_map.any():
        studies_hit = set(dirs.loc[excluded_by_map, "study"])
        patients_hit |= set(pairs.loc[pairs["study"].isin(studies_hit) & pairs["patient"].isin(excluded), "patient"])

    record = {
        "exclusion_list": os.path.abspath(exclusion_csv),
        "exclusion_sha256": digest,
        "exclusion_version": (frozen or {}).get("version"),
        "excluded_patients_listed": len(excluded),
        "study_map": os.path.abspath(study_map) if study_map else None,
        "study_map_sha256": sha256_file(study_map) if study_map else None,
        "manifests": [os.path.abspath(p) for p in manifests],
        "rows": int(rows),
        "study_folders": int(len(dirs)),
        "patients": int(dirs["path_patient"].nunique()),
        "excluded_rows": int(dirs.loc[excluded_rows, "rows"].sum()),
        "excluded_study_folders": int(excluded_rows.sum()),
        "excluded_patients": len(patients_hit),
        "unresolved_rows": int(dirs.loc[unresolved, "rows"].sum()),
        "off_layout_rows": int(dirs.loc[~on_layout, "rows"].sum()),
        "rows_not_in_study_map": int(dirs.loc[~mapped, "rows"].sum()) if pairs is not None else None,
        "layout_mismatch_studies": mismatch,
        "seconds": round(time.time() - start, 2),
    }
    problems = []
    if record["excluded_rows"]:
        problems.append(f"{record['excluded_rows']} rows ({record['excluded_study_folders']} studies, "
                        f"{record['excluded_patients']} patients) belong to excluded patients")
    if record["unresolved_rows"] > max_unresolved:
        problems.append(f"{record['unresolved_rows']} rows cannot be mapped to a patient (allowed {max_unresolved}; "
                        f"{record['off_layout_rows']} rows are not in the <root>/<year>/<patient>/<study>/<file> "
                        "layout)")
    if mismatch and not allow_layout_mismatch:
        problems.append(f"{mismatch} studies have a path patient folder that differs from the study map: "
                        f"the path layout is not <root>/<year>/<patient>/<study>/<file>")
    if problems:
        raise ExcludedPatientsError(
            f"Manifest check against {os.path.basename(exclusion_csv)} (sha256 {digest[:12]}) failed: "
            + "; ".join(problems) + ". Rebuild the manifest with the exclusion list (counts only shown).")
    if logger is not None:
        logger.info(f"Exclusion check passed: {record['rows']} rows, {record['patients']} patients, "
                    f"0 excluded; list sha256 {digest[:12]} ({record['seconds']} s)")
    return record
