# data/retrain_conditioning.py

"""Encoder-retrain conditioning labels: the view and acquisition of every training row, for the predictor-only
conditioning of encoder v3 (`model.predictor_conditioning`, src/datasets/utils/clip_conditioning.py).

One table per set of training manifests (the `datasets` of a run: the view-family manifests of
data/retrain_manifests.py and the stills manifest of data/retrain_stills.py). Each row of those manifests gets:

    view         video rows: the view label of `--views` (e.g. the build's `clips.parquet`, whose `view` column holds
                 the s5 labels the families were cut from), merged to its parent class (clip_conditioning.VIEWS);
                 a row without a label, and every still, is `unknown`
    acquisition  video rows: the effective acquisition category of `--acquisition` (the archive `videos.parquet`:
                 `acq_category` with `acq_confidence` and `acq_vendor_validated`, read with
                 data/build_manifests.py `effective_acq_category`, the rule the B-mode arm and the probes use);
                 stills: their `mode` in `--stills-kept` (`stills_kept.parquet`): CW and PW_TDI are spectral_doppler,
                 MMODE is mmode (`STILL_MODES`); anything else, or a row the tables lack, is `unknown`

A name outside the vocabularies stops the build (a table of another classifier). So does a manifest whose rows all
end up `unknown` where a label is expected: a manifest with video rows and no known view, or any manifest with no
known acquisition. That is what a path written differently in `--views`, `--acquisition` or `--stills-kept` than in
the manifests looks like (every row is found in the manifests, none in the label sources). The known fractions of
every manifest are printed; `--allow-unknown-manifests` builds anyway. Outputs (private: the rows are paths), in a
new folder written beside its final name and renamed into place:

    conditioning.csv   path, view, acquisition (vocabulary names), source_view (the label as read), kind
    MANIFEST.json      inputs and their sha256, vocabulary version, counts per manifest, view and acquisition

    python data/retrain_conditioning.py --manifest <retrain>/manifests_v1/train_plax.csv ... \\
        --manifest <retrain>/stills_v1/stills.csv --views <retrain>/manifests_v1/clips.parquet \\
        --acquisition <archive>/manifests/videos.parquet --stills-kept <retrain>/stills_v1/stills_kept.parquet \\
        --out <retrain>/conditioning_v1
"""

import argparse
import datetime
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_manifests import REPO_ROOT, effective_acq_category, ensure_outside_repo, git_commit, sha256  # noqa: E402

if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
from src.datasets.utils import clip_conditioning as cc  # noqa: E402
from src.datasets.utils import stills_check  # noqa: E402

STAGE_VERSION = "retrain_conditioning_v1"
OUTPUT = "conditioning.csv"
# Still `mode` -> acquisition category. The RADAR still table writes the keys of data/build_still_manifest.py MODES
# (CW, PW_TDI, MMODE: compared in lower case); its short values (cw, pw, mm) are accepted as well. PW_TDI is pulsed-
# wave and tissue Doppler, both spectral Doppler in the acquisition index.
STILL_MODES = {"cw": "spectral_doppler", "pw_tdi": "spectral_doppler", "mmode": "mmode",
               "pw": "spectral_doppler", "mm": "mmode"}


def read_table(path, columns, optional=()):
    """`columns` (required) and those of `optional` that exist, from a Parquet or CSV table, as strings or bools."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        names = set(pq.ParquetFile(path).schema_arrow.names)
    else:
        names = set(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in columns if c not in names]
    if missing:
        raise SystemExit(f"{os.path.basename(path)}: no columns {missing}.")
    use = [*columns, *[c for c in optional if c in names]]
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=use)
    return pd.read_csv(path, usecols=use, dtype=str, keep_default_na=False)


def as_flag(values):
    """Booleans from a bool column or from text ("true"/"1"); missing is False."""
    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin(["true", "1"])


def manifest_rows(paths):
    """(row paths, manifest index of each row) over the manifests, in order."""
    rows, index = [], []
    for i, path in enumerate(paths):
        found = stills_check.manifest_paths(path)
        if not found:
            raise SystemExit(f"--manifest {i}: no row.")
        rows += found
        index += [i] * len(found)
    return rows, np.asarray(index)


def build(args):
    ensure_outside_repo(args.out, "--out")
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        raise SystemExit(f"--out {out} exists: builds are never overwritten, choose a new folder.")
    inputs = {"manifests": [{"path": os.path.abspath(p), "sha256": sha256(p)} for p in args.manifest]}
    rows, manifest_of = manifest_rows(args.manifest)
    table = pd.DataFrame({"path": rows, "manifest": manifest_of})
    if table.path.duplicated().any():
        # The family manifests are disjoint and a still is no clip: a repeated row means the wrong manifests.
        raise SystemExit(f"{int(table.path.duplicated().sum())} rows repeat a path of another row.")
    table["kind"] = np.where([stills_check.is_image_path(p) for p in table.path], "still", "video")

    views = read_table(args.views, ["video_path", args.views_column])
    inputs["views"] = {"path": os.path.abspath(args.views), "sha256": sha256(args.views), "column": args.views_column}
    views = views.drop_duplicates("video_path").set_index("video_path")[args.views_column]
    acq = read_table(args.acquisition, ["video_path", "acq_category", "acq_confidence"], ("acq_vendor_validated",))
    inputs["acquisition"] = {"path": os.path.abspath(args.acquisition), "sha256": sha256(args.acquisition)}
    acq = acq.drop_duplicates("video_path").reset_index(drop=True)
    if "acq_vendor_validated" in acq:
        acq["acq_vendor_validated"] = as_flag(acq.acq_vendor_validated)
    acq_category = pd.Series(effective_acq_category(acq).to_numpy(dtype=object), index=acq.video_path)

    video = table.kind.eq("video")
    source_view = table.path.map(views).where(video, "")
    table["source_view"] = source_view.fillna("").astype(str)
    table["acquisition"] = table.path.map(acq_category).where(video, "").fillna("").astype(str)
    stills_record = None
    if args.stills_kept:
        kept = read_table(args.stills_kept, ["png_path"], ("mode",))
        inputs["stills_kept"] = {"path": os.path.abspath(args.stills_kept), "sha256": sha256(args.stills_kept)}
        if "mode" not in kept:
            print("[conditioning] --stills-kept has no `mode` column: every still is acquisition unknown.")
            kept["mode"] = ""
        mode = kept.drop_duplicates("png_path").set_index("png_path")["mode"].fillna("").astype(str).str.lower()
        still_acq = table.path.map(mode).map(STILL_MODES)
        table.loc[~video, "acquisition"] = still_acq[~video].fillna("").astype(str)
        stills_record = {"modes": STILL_MODES}
    elif (~video).any():
        print("[conditioning] no --stills-kept: every still is acquisition unknown.")

    # Names -> vocabulary (refuses any name outside it, with counts).
    try:
        view_ids = cc.names_to_ids(table.source_view, cc.view_id, "view")
        acq_ids = cc.names_to_ids(table.acquisition, cc.acquisition_id, "acquisition")
    except cc.ConditioningError as e:
        raise SystemExit(str(e))
    view_names, acq_names = [*cc.VIEWS, cc.UNKNOWN], [*cc.ACQUISITIONS, cc.UNKNOWN]
    table["view"] = [view_names[i] for i in view_ids]
    table["acquisition"] = [acq_names[i] for i in acq_ids]

    def counts(part):
        return {"rows": int(len(part)), "stills": int(part.kind.eq("still").sum()),
                "view_known": int(part.view.ne(cc.UNKNOWN).sum()),
                "acquisition_known": int(part.acquisition.ne(cc.UNKNOWN).sum()),
                "views": {str(k): int(v) for k, v in part.view.value_counts().sort_index().items()},
                "acquisitions": {str(k): int(v) for k, v in part.acquisition.value_counts().sort_index().items()}}

    per_manifest = [counts(table[table.manifest == i]) for i in range(len(args.manifest))]
    empty = []
    for i, c in enumerate(per_manifest):
        print(f"[conditioning] manifest {i}: {c['rows']} rows ({c['stills']} stills), known view "
              f"{c['view_known'] / c['rows']:.1%}, known acquisition {c['acquisition_known'] / c['rows']:.1%}")
        # Stills have no view label (the classifier labels clips), so a stills manifest needs no known view.
        if (c["rows"] > c["stills"] and not c["view_known"]) or not c["acquisition_known"]:
            empty.append(i)
    if empty and not args.allow_unknown_manifests:
        raise SystemExit(f"Manifests {empty} have no known view (video rows) or no known acquisition: the label "
                         "sources probably write their paths differently. Check them, or pass "
                         "--allow-unknown-manifests.")

    tmp = f"{out}.partial-{os.getpid()}"
    os.makedirs(tmp, mode=0o700)
    try:
        table[["path", "view", "acquisition", "source_view", "kind"]].to_csv(os.path.join(tmp, OUTPUT), index=False)
        info = {
            "stage": STAGE_VERSION, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"), "command": sys.argv, "git_commit": git_commit(),
            "vocabulary": {k: v for k, v in cc.vocabulary_record(0.0).items() if k != "unknown_prob"},
            "inputs": inputs, "stills": stills_record,
            "counts": {"all": counts(table), "manifests": per_manifest,
                       "allowed_unknown_manifests": empty if args.allow_unknown_manifests else []},
            "outputs": {OUTPUT: {"sha256": sha256(os.path.join(tmp, OUTPUT)), "rows": int(len(table))}},
        }
        with open(os.path.join(tmp, "MANIFEST.json"), "w") as f:
            json.dump(info, f, indent=2)
        # The trainer's own reader on the file as written.
        try:
            cc.load_labels(os.path.join(tmp, OUTPUT))
        except cc.ConditioningError as e:
            raise SystemExit(f"The trainer's reader refused the new table: {e}")
        if os.path.exists(out):
            raise SystemExit(f"--out {out} appeared during the build; the build is left in {tmp}.")
        os.rename(tmp, out)
    except BaseException:
        if os.path.isdir(tmp) and not os.path.exists(out):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"[conditioning] {len(table)} rows -> {out}")
    print(f"[conditioning] views known: {int((table.view != cc.UNKNOWN).sum())}, acquisitions known: "
          f"{int((table.acquisition != cc.UNKNOWN).sum())}")
    return info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", action="append", required=True,
                   help="a training manifest (`<path> <label>` rows); repeat for every entry of `data.datasets`")
    p.add_argument("--views", required=True, help="table with video_path and the view column (e.g. clips.parquet)")
    p.add_argument("--views-column", default="view")
    p.add_argument("--acquisition", required=True,
                   help="table with video_path, acq_category, acq_confidence[, acq_vendor_validated] "
                        "(the archive videos.parquet)")
    p.add_argument("--stills-kept", help="stills_kept.parquet of the stills manifest (png_path, mode)")
    p.add_argument("--allow-unknown-manifests", action="store_true",
                   help="build even when a manifest has no known view (video rows) or no known acquisition")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    return build(parse_args(argv))


if __name__ == "__main__":
    main()
