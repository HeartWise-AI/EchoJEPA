# data/make_study_targets.py

"""Study-level targets for the study multi-task probe (`evals/study_multitask_frozen`) from the
cleaned DeepECHO report export.

Each report row (one TTE study) becomes one row of targets: raw measurements for regression
heads, 0/1 columns for binary heads and class indices for classification heads, derived with
the rules of `TARGETS` (PanEcho's label definitions where one exists, the ASE cutoffs the
MHI - PanEcho mapping uses otherwise). A value the rule cannot decide stays empty, and the
probe masks it. Reports are linked to studies through the PACS index (accession number ->
StudyInstanceUID), as `link_ef_labels.py` does; with `--videos`, the targets are joined onto
the issue #6 `videos.csv` (one row per video, `study_id` = StudyInstanceUID) to give the long
manifest the probe reads.

Example:
    python data/make_study_targets.py \\
        --reports /media/data1/ravram/DeepECHO/TTE_reports_concat/df_report_2006_2026_clean_labels_v2.parquet \\
        --pacs /media/data1/datasets/echo/database_tte_2009_2024.csv \\
        --videos <probe_manifests>/videos.csv --out-dir <targets_dir>

The bicuspid aortic valve and pericardial effusion targets are read, not derived, from the report labels v2 columns
of `df_report_2006_2026_clean_labels_v2.parquet` (`data/derive_report_labels.py`); an export without them is refused.
Targets built before the v2 labels (a binary text-derived `pericardial_effusion`) cannot be rebuilt by this version:
that rule is in the git history. By default a bicuspid study the labelling masks (prosthesis, uncertain_only,
no_av_text) stays empty; `--bicuspid-negative-reasons` sets the masked studies of the reasons it names to 0
(tricuspid: a valve the report does not call bicuspid is read as tricuspid), adds the non-target column
`bicuspid_av_default_reason` and records the rule and its counts in `targets_info.json`. The labels v2.1 reasons
`ross` and `transplant` (`derive_report_labels.py assemble --mask-ross-transplant`) always stay empty. With it,
`--bicuspid-keep-bav-patient-masked` keeps those studies of a patient with a bicuspid report (`bav_patient`) empty;
`--bicuspid-mask-conflict-patients`, applied last and usable alone, empties every study of a conflict patient
(`bav_patient_conflict`), positives included. Either adds the non-target column `bicuspid_av_masked_by` (`bav_patient`
or `conflict_patient`, empty otherwise); `bicuspid_av_default_reason` names only the studies that end at 0.

Writes `study_targets.csv` (one row per linked study), `videos_with_targets.csv` (with
`--videos`) and `targets_info.json` (every target's task, rule, units and distribution per
split). The outputs hold study identifiers: keep them outside the repository.

The outputs are one build: they are written to a staging folder inside `--out-dir` and only then moved into place,
`targets_info.json` last, with the sha256 of the CSVs it belongs to. A build that stops early leaves the previous
outputs as they were; one that stops while moving leaves no `targets_info.json`, so an incomplete set is visible.
A lock file in `--out-dir` refuses a second build into the same folder while one is running.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from build_manifests import ensure_outside_repo, normalize_id

# PanEcho class orders, kept so a head's classes compare directly with PanEcho's outputs.
THREE_WAY = {"mild": 0, "modsev": 1, "normal": 2}            # LVSize, RVSize, LASize, LVSystolicFunction
DIASTOLIC = {"mild_indeterminate": 0, "modsev": 1, "normal": 2}
REGURG = {"mild": 0, "modsev": 1, "none_trace": 2}            # MV/TV/AV regurgitation
AV_STENOSIS = {"mild_moderate": 0, "none": 1, "severe": 2}


def grade(series):
    """A referring regurgitation grade as a number in [0, 4]: `0.5` and `Trace` mean trace,
    severe words mean 4, date artefacts and anything else outside [0, 4] are missing."""
    def one(value):
        if pd.isna(value):
            return np.nan
        text = str(value).strip().lower()
        if "trace" in text or text.startswith("<"):
            return 0.5
        if "sév" in text or "sev" in text:
            return 4.0
        if "-" in text or ":" in text:
            return np.nan
        try:
            number = float(text)
        except ValueError:
            return np.nan
        return number if 0.0 <= number <= 4.0 else np.nan
    return series.map(one)


def regurg_class(g):
    """PanEcho's regurgitation classes from a cleaned grade: <= 0.5 none/trace, < 2 mild, else moderate/severe."""
    return np.where(g.isna(), np.nan, np.where(g <= 0.5, REGURG["none_trace"], np.where(g < 2, REGURG["mild"], REGURG["modsev"])))


def three_way(value, mild_from, modsev_from):
    """Normal below `mild_from`, mild in [mild_from, modsev_from), moderate/severe from `modsev_from`."""
    return np.where(value.isna(), np.nan, np.where(value >= modsev_from, THREE_WAY["modsev"],
                                                   np.where(value >= mild_from, THREE_WAY["mild"], THREE_WAY["normal"])))


def binary(condition, known):
    """1 where `condition`, 0 where `known` and not `condition`, missing elsewhere."""
    return np.where(~known, np.nan, condition.astype(float))


def diastolic_class(series):
    text = series.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=series.index)
    out[text == "grade 0"] = DIASTOLIC["normal"]
    out[(text == "grade 1") | text.str.contains("indétermin", na=False)] = DIASTOLIC["mild_indeterminate"]
    out[text.isin(["grade 2", "grade 3", "grade 4"])] = DIASTOLIC["modsev"]
    return out


# Report labels v2 (`data/derive_report_labels.py`), read as they are. `bav_label` is per patient (every study of a
# patient with a bicuspid, unicuspid or quadricuspid valve is 1) and already empty for a prosthesis and every study
# after a valve replacement, for a patient with hedged statements only, and for a report without aortic valve or
# conclusion text; labels v2.1 also masks a Ross procedure and a heart transplant (and every later study) like a
# prosthesis. `pe_class3`: 0 no effusion, 1 present but not significant, 2 significant (moderate or severe,
# largest measurement over 10 mm, or a haemodynamic effect); empty when the pericardium is not mentioned.
LABELS_V2 = ("bav_label", "bav_label_reason", "bav_patient_conflict", "pe_class3", "pe_significant", "pe_present")
BAV_REASONS = {"bav_patient": 1.0, "negative": 0.0,
               "prosthesis": np.nan, "uncertain_only": np.nan, "no_av_text": np.nan,   # masked by the labelling
               "ross": np.nan, "transplant": np.nan}                                     # labels v2.1 only
EFFUSION = {"none": 0, "present_not_significant": 1, "significant": 2}
# The masked reasons `--bicuspid-negative-reasons` may turn into 0 (tricuspid): a valve the report does not call
# bicuspid is read as tricuspid. Positives and stated negatives never change, and neither do the reasons whose native
# valve is gone (a Ross procedure, a heart transplant): they always stay empty.
ALWAYS_MASKED_BAV_REASONS = ("ross", "transplant")
MASKED_BAV_REASONS = tuple(reason for reason, value in BAV_REASONS.items()
                           if np.isnan(value) and reason not in ALWAYS_MASKED_BAV_REASONS)
MASKED_BY = ("bav_patient", "conflict_patient")   # values of the non-target column `bicuspid_av_masked_by`.


def check_bav_patient(r):
    """Stop on an export without `bav_patient` (the patient has a bicuspid report), or one that disagrees with
    `bav_label_reason` or `bav_patient_conflict`. Only `--bicuspid-keep-bav-patient-masked` reads it."""
    if "bav_patient" not in r.columns:
        raise ValueError("The report export has no bav_patient: --bicuspid-keep-bav-patient-masked needs it "
                         "(report labels v2, data/derive_report_labels.py).")
    bav, reason = labels_flag(r["bav_patient"]), r["bav_label_reason"].astype("string")
    if (~bav[reason == "bav_patient"]).any() or bav[reason.isin(["negative", "uncertain_only"])].any():
        raise ValueError("bav_patient disagrees with bav_label_reason.")
    if (labels_flag(r["bav_patient_conflict"]) & ~bav).any():
        raise ValueError("bav_patient_conflict is True for a patient whose bav_patient is False.")


def bicuspid_rule(r, negative_reasons=(), keep_bav_patient_masked=False, mask_conflict_patients=False):
    """`bicuspid_av` from `bav_label`, in two steps. An empty report whose reason is one of `negative_reasons` becomes 0
    (tricuspid), except, with `keep_bav_patient_masked`, one of a patient with a bicuspid report (`bav_patient`); then,
    with `mask_conflict_patients`, every report of a conflict patient (`bav_patient_conflict`) is empty, positives
    included. Also gives `before_conflict` (the value before the second step), `default_reason` (the reason of a report
    that ends at 0 by the first step) and `masked_by` (`conflict_patient`, else `bav_patient` for a report the exception
    kept empty)."""
    if set(negative_reasons) - set(MASKED_BAV_REASONS):
        raise ValueError(f"{sorted(set(negative_reasons) - set(MASKED_BAV_REASONS))} cannot be set to 0; choose from "
                         f"{', '.join(MASKED_BAV_REASONS)}.")
    reason = r["bav_label_reason"].astype("string")
    named = reason.isin(list(negative_reasons)).fillna(False).astype(bool)
    kept = pd.Series(False, index=r.index)
    if keep_bav_patient_masked:
        check_bav_patient(r)
        kept = named & labels_flag(r["bav_patient"])
    conflict = labels_flag(r["bav_patient_conflict"]) & bool(mask_conflict_patients)
    before = labels_number(r["bav_label"]).mask(named & ~kept, 0.0)
    masked_by = pd.Series(pd.NA, index=r.index, dtype="string").mask(kept, "bav_patient")
    masked_by = masked_by.mask(conflict, "conflict_patient")
    return pd.DataFrame({"before_conflict": before, "bicuspid_av": before.mask(conflict),
                         "default_reason": reason.where(named & ~kept & ~conflict), "masked_by": masked_by})


def labels_number(series):
    """A v2 label column as numbers; a non-empty value that is not a number stops the build."""
    value = pd.to_numeric(series, errors="coerce")
    if (series.notna() & value.isna()).any():
        raise ValueError(f"{series.name} holds values that are not numbers.")
    return value.astype(float)


def labels_flag(series):
    """A True/False column, from a parquet (bool) or a CSV (text): anything else stops the build."""
    text = series.astype("string").str.strip().str.lower()
    flag = text.map({"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False})
    if flag.isna().any():
        raise ValueError(f"{series.name} holds values other than True and False.")
    return flag.astype(bool)


def check_labels_v2(r):
    """Stop on an export without the v2 label columns, or with values these targets do not expect."""
    missing = [c for c in LABELS_V2 if c not in r.columns]
    if missing:
        raise ValueError(f"The report export has no {missing}: these targets need the report labels v2 "
                         "(df_report_2006_2026_clean_labels_v2.parquet, data/derive_report_labels.py).")
    reason = r["bav_label_reason"].astype("string")
    unknown = sorted(set(reason.dropna()) - set(BAV_REASONS))
    if unknown or reason.isna().any():
        raise ValueError(f"bav_label_reason has values these targets do not know: {unknown or ['<empty>']}.")
    expected = reason.map(BAV_REASONS).astype(float)
    bav = labels_number(r["bav_label"])
    if not ((bav == expected) | (bav.isna() & expected.isna())).all():
        raise ValueError("bav_label disagrees with bav_label_reason (or holds values other than 0, 1 and empty).")
    pe = labels_number(r["pe_class3"])
    if not (pe.isna() | pe.isin(list(EFFUSION.values()))).all():
        raise ValueError("pe_class3 holds values other than 0, 1, 2 and empty.")
    for column, derived in (("pe_significant", pe == 2), ("pe_present", pe >= 1)):
        value = labels_number(r[column])
        if not (value.isna() == pe.isna()).all() or not (value[pe.notna()] == derived[pe.notna()]).all():
            raise ValueError(f"{column} disagrees with pe_class3.")
    labels_flag(r["bav_patient_conflict"])


def derive(r, bicuspid_negative_reasons=(), keep_bav_patient_masked=False, mask_conflict_patients=False):
    """The target columns from the cleaned report table `r` (one row per report). `bicuspid_av` is 0 instead of empty
    for the reports whose `bav_label_reason` is one of `bicuspid_negative_reasons` (masked reasons only), with the
    exception and the conflict step of `bicuspid_rule`."""
    t = pd.DataFrame(index=r.index)
    ef = r["Visually Estimated EF"]
    ivsd, lvpwd = r["IVS Diastole Thickness (2D)"], r["LVIW Diastolic Thickness (2D)"]
    lvidd = r["LVID Diastole (2D)"]
    rv_basal = r["RV Basal Diastolic Dimension"]
    lavi = r["LA Volume Index (BP MOD) DuBois"] * 1000.0      # the export holds L/m2; PanEcho uses mL/m2.
    la_dim = r["LA Dimension"]
    av_v = r["AV Peak Velocity"] / 100.0                       # cm/s -> m/s
    av_grad, ava = r["AV Mean Gradient"], r["AV Area (Cont Eq VTI)"]
    tr_v = r["TR Peak Velocity"] / 100.0
    lvot_v = r["[MeasurementsDoppler]_[LVOTPeakVelocity]"] / 100.0
    mr, tr, ar, pr = (grade(r[c]) for c in ("Referring MR Grade", "Referring TR Grade", "Referring AR Grade",
                                            "Referring PR Grade"))
    rv_fn = r["MHI VD fonction systolique"].astype(float).replace(-1, np.nan)   # 0 normal .. 3 severe, -1 missing.

    # Regression targets, in the report's units (PanEcho's where they differ).
    t["lvef"] = ef
    t["rvsp"] = r["RV Systolic Pressure"]
    t["lvidd"] = lvidd
    t["lvids"] = r["LVID Systole (2D)"]
    t["ivsd"] = ivsd
    t["lvpwd"] = lvpwd
    t["lvot_diameter"] = r["LVOT Diameter"]
    t["la_dimension"] = la_dim
    t["lavi"] = lavi
    t["rv_basal_diameter"] = rv_basal
    t["tapse"] = r["TAPSE"]
    t["rv_s_prime"] = r["TV Lateral Ann s' Velocity"]
    t["av_peak_velocity"] = av_v
    t["av_mean_gradient"] = av_grad
    t["av_area"] = ava
    t["tr_peak_velocity"] = tr_v
    t["e_over_e_prime"] = r[["MV E/e' (Lateral)", "MV E/e' (Septal)"]].mean(axis=1, skipna=False)
    t["aortic_root"] = r["Sinus of Valsalva Diameter"]
    t["ivc_diameter"] = r["IVC Diameter (Exp 2D)"]

    # Binary targets (0/1, missing when undecidable).
    t["reduced_ef_40"] = binary(ef < 40, ef.notna())
    t["lvef_le_45"] = binary(ef <= 45, ef.notna())
    walls = ivsd.notna() & lvpwd.notna()
    t["lvh_any"] = binary((ivsd >= 1.1) & (lvpwd >= 1.1), walls)
    t["lvh_modsev"] = binary((ivsd >= 1.3) & (lvpwd >= 1.3), walls)
    t["rv_dysfunction"] = binary(rv_fn >= 1, rv_fn.notna())
    t["rv_dilated"] = binary(rv_basal >= 4.2, rv_basal.notna())
    t["rap_elevated"] = binary(r["RA Pressure"] >= 8, r["RA Pressure"].notna())
    lvot_grad = 4.0 * lvot_v**2
    t["lvot_obstruction"] = binary(lvot_grad >= 20, lvot_v.notna() & (lvot_v > 0) & (lvot_v <= 4))
    mv_area, mv_grad, mv_pht = r["MV Area (Cont Eq VTI)"], r["MV Mean Gradient"], r["MV PHT"]   # PHT in seconds.
    mv_known = mv_area.notna() | mv_grad.notna() | mv_pht.notna()
    t["mv_stenosis"] = binary((mv_area <= 1.5) | (mv_grad >= 5) | (mv_pht >= 0.150), mv_known)
    as_known = ava.notna() | av_grad.notna() | av_v.notna()
    as_severe = (ava < 1.0) | (av_grad >= 40) | (av_v >= 4.0)
    as_any = as_severe | ((ava >= 1.0) & (ava <= 1.5)) | ((av_grad >= 20) & (av_grad < 40)) | ((av_v >= 3.0) & (av_v < 4.0))
    t["as_present"] = binary(as_any, as_known)
    t["as_severe"] = binary(as_severe, as_known)
    for name, g in (("mr_modsev", mr), ("tr_modsev", tr), ("ar_modsev", ar), ("pr_modsev", pr)):
        t[name] = binary(g >= 2, g.notna())
    check_labels_v2(r)
    t["pericardial_effusion"] = labels_number(r["pe_class3"])         # 3 classes, see EFFUSION.
    # EchoNext's structural-heart-disease composite (without its effusion component): any of
    # EF <= 45, a wall >= 1.3 cm, AS mean gradient >= 20, moderate+ regurgitation, RV dysfunction
    # >= 2, PASP (RVSP) >= 45, TR peak gradient >= 32. As in EchoNext, a component that was not
    # measured counts as absent; the label is missing only when no component is known at all.
    components = pd.DataFrame({
        "ef": binary(ef <= 45, ef.notna()),
        "wall": binary((ivsd >= 1.3) | (lvpwd >= 1.3), ivsd.notna() | lvpwd.notna()),
        "as": binary(av_grad >= 20, av_grad.notna()),
        "regurg": binary((mr >= 2) | (ar >= 2) | (tr >= 2) | (pr >= 2), mr.notna() | ar.notna() | tr.notna() | pr.notna()),
        "rv": binary(rv_fn >= 2, rv_fn.notna()),
        "pasp": binary(r["RV Systolic Pressure"] >= 45, r["RV Systolic Pressure"].notna()),
        "tr_grad": binary(4.0 * tr_v**2 >= 32, tr_v.notna()),
    })
    any_positive = (components == 1).any(axis=1)
    any_known = components.notna().any(axis=1)
    t["shd_composite"] = np.where(any_positive, 1.0, np.where(any_known, 0.0, np.nan))

    # Classification targets (class indices in PanEcho's order).
    t["lv_systolic_function"] = np.where(ef.isna(), np.nan, np.where(ef >= 54, THREE_WAY["normal"],
                                                                      np.where(ef <= 40, THREE_WAY["modsev"], THREE_WAY["mild"])))
    t["lv_size"] = three_way(lvidd, 5.2 + 1e-9, 6.4)          # <= 5.2 normal, 5.2-6.4 mild, >= 6.4 mod/sev.
    t["rv_size"] = three_way(rv_basal, 4.2, 5.0)
    la_by_volume = three_way(lavi, 34 + 1e-9, 41 + 1e-9)       # <= 34 normal, 34-41 mild, > 41 mod/sev.
    la_by_dimension = three_way(la_dim, 4.0 + 1e-9, 4.6 + 1e-9)
    t["la_size"] = np.where(lavi.notna(), la_by_volume, la_by_dimension)
    t["lv_diastolic_function"] = diastolic_class(r["MHI VG Fonction diastolique"])
    t["av_stenosis"] = np.where(~as_known, np.nan, np.where(as_severe, AV_STENOSIS["severe"],
                                                            np.where(as_any, AV_STENOSIS["mild_moderate"], AV_STENOSIS["none"])))
    t["mr_grade"] = regurg_class(mr)
    t["tr_grade"] = regurg_class(tr)
    t["ar_grade"] = regurg_class(ar)

    # Added after the first target set: last, so the earlier columns keep their place in the outputs.
    t["bicuspid_av"] = bicuspid_rule(r, bicuspid_negative_reasons, keep_bav_patient_masked,
                                     mask_conflict_patients)["bicuspid_av"]
    t["pericardial_effusion_significant"] = labels_number(r["pe_significant"])
    t["pericardial_effusion_present"] = labels_number(r["pe_present"])
    return t


TASKS = {name: "regression" for name in (
    "lvef", "rvsp", "lvidd", "lvids", "ivsd", "lvpwd", "lvot_diameter", "la_dimension", "lavi", "rv_basal_diameter",
    "tapse", "rv_s_prime", "av_peak_velocity", "av_mean_gradient", "av_area", "tr_peak_velocity", "e_over_e_prime",
    "aortic_root", "ivc_diameter")}
TASKS.update({name: "binary" for name in (
    "reduced_ef_40", "lvef_le_45", "lvh_any", "lvh_modsev", "rv_dysfunction", "rv_dilated", "rap_elevated",
    "lvot_obstruction", "mv_stenosis", "as_present", "as_severe", "mr_modsev", "tr_modsev", "ar_modsev", "pr_modsev",
    "bicuspid_av", "pericardial_effusion_significant", "pericardial_effusion_present", "shd_composite")})
TASKS.update({name: "classification" for name in (
    "lv_systolic_function", "lv_size", "rv_size", "la_size", "lv_diastolic_function", "av_stenosis", "mr_grade",
    "tr_grade", "ar_grade", "pericardial_effusion")})
CLASSES = {"lv_systolic_function": THREE_WAY, "lv_size": THREE_WAY, "rv_size": THREE_WAY, "la_size": THREE_WAY,
           "lv_diastolic_function": DIASTOLIC, "av_stenosis": AV_STENOSIS, "mr_grade": REGURG, "tr_grade": REGURG,
           "ar_grade": REGURG, "pericardial_effusion": EFFUSION}
UNITS = {"lvef": "%", "rvsp": "mmHg", "lvidd": "cm", "lvids": "cm", "ivsd": "cm", "lvpwd": "cm", "lvot_diameter": "cm",
         "la_dimension": "cm", "lavi": "mL/m2", "rv_basal_diameter": "cm", "tapse": "cm", "rv_s_prime": "cm/s",
         "av_peak_velocity": "m/s", "av_mean_gradient": "mmHg", "av_area": "cm2", "tr_peak_velocity": "m/s",
         "e_over_e_prime": "ratio", "aortic_root": "cm", "ivc_diameter": "cm"}


def describe(targets, split=None):
    """Per target: the task, how many studies have it and its distribution (percentiles for
    regression, prevalence for binary, class fractions for classification)."""
    info = {}
    for name, task in TASKS.items():
        values = targets[name].dropna()
        entry = {"task": task, "n": int(len(values)), "coverage": float(len(values) / max(len(targets), 1))}
        if task == "regression":
            entry["units"] = UNITS[name]
            if len(values):
                q = values.quantile([0.05, 0.5, 0.95])
                entry.update(p5=float(q.iloc[0]), median=float(q.iloc[1]), p95=float(q.iloc[2]),
                             mean=float(values.mean()), std=float(values.std(ddof=0)))
        elif task == "binary":
            entry["prevalence"] = float(values.mean()) if len(values) else None
        else:
            counts = values.value_counts().sort_index()
            entry["classes"] = {label: int(counts.get(index, 0)) for label, index in CLASSES[name].items()}
        info[name] = entry
    return info


def default_counts(rows, reasons):
    """Studies per reason of `reasons` whose bicuspid_av `--bicuspid-negative-reasons` set to 0, and their total."""
    counts = rows["bicuspid_av_default_reason"].value_counts()
    return {**{reason: int(counts.get(reason, 0)) for reason in reasons}, "total": int(counts.sum())}


def masked_counts(rows, values):
    """Studies per `bicuspid_av_masked_by` value of `values` that the rule made or kept empty, and their total."""
    counts = rows["bicuspid_av_masked_by"].value_counts()
    return {**{value: int(counts.get(value, 0)) for value in values}, "total": int(counts.sum())}


def conflict_counts(before):
    """The conflict studies `--bicuspid-mask-conflict-patients` emptied, by their bicuspid_av before that step."""
    return {"was_1": int((before == 1).sum()), "was_0": int((before == 0).sum()), "was_empty": int(before.isna().sum()),
            "total": int(len(before))}


def bicuspid_rule_text(reasons, keep, conflict):
    """The `rule` sentence of `bicuspid_av_rule` in `targets_info.json`."""
    text = "bav_label as given"
    if reasons:
        text += "; an empty bav_label whose bav_label_reason is one of negative_reasons is 0 (tricuspid)"
        if keep:
            text += (", except a study of a patient with a bicuspid report (bav_patient), which stays empty "
                     "(bicuspid_av_masked_by bav_patient)")
        text += "; the other masked reasons stay empty"
    if conflict:
        return text + ("; then every study of a patient with a bicuspid and a tricuspid or denied report "
                       "(bav_patient_conflict) is empty, positives included (bicuspid_av_masked_by conflict_patient). "
                       "The other positives and stated negatives are unchanged.")
    return text + ". Positives and stated negatives are unchanged."


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reports", required=True, help="The cleaned DeepECHO report export (.parquet or .csv).")
    p.add_argument("--pacs", required=True, help="PACS index (AccessionNumber, StudyInstanceUID, PatientID).")
    p.add_argument("--videos", help="The issue #6 videos.csv; its rows get the targets of their study.")
    p.add_argument("--out-dir", required=True, help="Output folder; must be outside this repository.")
    p.add_argument("--report-accession-col", default="AccessionNumber")
    p.add_argument("--report-patient-col", default="Dossier")
    p.add_argument("--pacs-accession-col", default="AccessionNumber")
    p.add_argument("--pacs-study-col", default="StudyInstanceUID")
    p.add_argument("--pacs-patient-col", default="PatientID")
    p.add_argument("--study-col", default="study_id", help="Study column of videos.csv.")
    p.add_argument("--split-col", default="split", help="Split column of videos.csv, for the per-split report.")
    p.add_argument("--bicuspid-negative-reasons", type=negative_reasons, default=(), metavar="REASONS",
                   help="Comma-separated masked reasons whose bicuspid_av becomes 0 (tricuspid) instead of empty: any of "
                        f"{','.join(MASKED_BAV_REASONS)}. Default: none, every masked study stays empty.")
    p.add_argument("--bicuspid-keep-bav-patient-masked", action="store_true",
                   help="With --bicuspid-negative-reasons: a masked study of a patient with a bicuspid report "
                        "(bav_patient) stays empty instead of becoming 0. Needs the export's bav_patient column.")
    p.add_argument("--bicuspid-mask-conflict-patients", action="store_true",
                   help="bicuspid_av is empty for every study of a conflict patient (bav_patient_conflict), positives "
                        "included; applied last.")
    args = p.parse_args(argv)
    if args.bicuspid_keep_bav_patient_masked and not args.bicuspid_negative_reasons:
        p.error("--bicuspid-keep-bav-patient-masked only applies with --bicuspid-negative-reasons.")
    return args


def negative_reasons(text):
    """`--bicuspid-negative-reasons`: masked reasons only, in `MASKED_BAV_REASONS` order."""
    given = {reason.strip() for reason in text.split(",") if reason.strip()}
    unknown = sorted(given - set(MASKED_BAV_REASONS))
    if unknown:
        raise argparse.ArgumentTypeError(f"{unknown} are not masked bicuspid reasons; choose from "
                                         f"{', '.join(MASKED_BAV_REASONS)}.")
    return tuple(reason for reason in MASKED_BAV_REASONS if reason in given)


PLACEHOLDER_IDS = frozenset({"INCONNU", "N/A", "NA", "NAN", "NONE", "NULL", "UNKNOWN"})


def id_text(series):
    """`normalize_id`, and an integer that a float column wrote as `10.0` back to `10`. Zeros at the front stay."""
    return normalize_id(series).str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def usable_ids(series):
    """`id_text`, then missing for an id that names no one: only punctuation and zeros, or a word that stands for no id
    (`PLACEHOLDER_IDS`). Any other id, of letters or of digits, is someone's."""
    ids = id_text(series)
    return ids.mask(ids.str.fullmatch(r"[\W_0]*") | ids.str.upper().isin(PLACEHOLDER_IDS))


def patient_key(series):
    """What two patient ids are compared by: `usable_ids` without the zeros at the front, so `00010` is `10`, and
    missing compares equal to nothing, itself included."""
    return usable_ids(series).str.lstrip("0")


def read_reports(path, args):
    """The report export, with its identifier columns as written. In a CSV, pandas would otherwise read `001` as 1,
    and every id of a column with a blank as a float."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    ids = {args.report_accession_col: str, args.report_patient_col: str}
    return pd.read_csv(path, dtype=ids, low_memory=False)


def link_studies(reports, pacs, args):
    """One row per study: the report's targets keyed by StudyInstanceUID through the accession
    number. Accessions found in several PACS studies, or reports disagreeing on a study, are dropped,
    and a blank accession links nothing (pandas would match two blanks to each other). A report links
    only if both sides name the same patient: two ids that name no one agree on nothing."""
    reports = reports.assign(accession=id_text(reports[args.report_accession_col]),
                             report_patient=id_text(reports[args.report_patient_col]))
    pacs = pacs.rename(columns={args.pacs_accession_col: "accession", args.pacs_study_col: "study_id",
                                args.pacs_patient_col: "pacs_patient"})
    pacs = pacs.assign(accession=id_text(pacs.accession), study_id=normalize_id(pacs.study_id),
                       pacs_patient=id_text(pacs.pacs_patient))
    reports, pacs = reports[reports.accession.fillna("") != ""], pacs[pacs.accession.fillna("") != ""]
    pacs = pacs.drop_duplicates(["accession", "study_id"])
    ambiguous = pacs.accession.duplicated(keep=False)
    print(f"[pacs]   {int(ambiguous.sum())} accession rows map to several studies: dropped.")
    pacs = pacs[~ambiguous]
    linked = reports.merge(pacs[["accession", "study_id", "pacs_patient"]], on="accession", how="inner")
    same = (patient_key(linked.report_patient) == patient_key(linked.pacs_patient)).fillna(False)
    print(f"[join]   {len(linked)} of {len(reports)} reports found in the PACS index; "
          f"{int((~same).sum())} with another or no patient id dropped.")
    linked = linked[same]
    dup = linked.study_id.duplicated(keep=False)
    if dup.any():
        print(f"[drop]   {linked.loc[dup, 'study_id'].nunique()} studies with several reports: dropped.")
        linked = linked[~dup]
    return linked


OUTPUTS = ("study_targets.csv", "videos_with_targets.csv")    # CSVs of one build; targets_info.json describes them.
INFO = "targets_info.json"
LOCK = ".make_study_targets.lock"


@contextlib.contextmanager
def build_lock(out_dir):
    """Hold `out_dir`'s lock for one build; refuse when another build holds it."""
    path = os.path.join(out_dir, LOCK)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"another build is writing to {out_dir} ({LOCK} exists); if none is running, "
                           f"delete {path} and run again.") from None
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
        os.close(fd)
        yield
    finally:
        os.remove(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(stage, out_dir, info):
    """Move a staged build into `out_dir`: the old `targets_info.json` goes first and the new one comes last, with the
    CSVs' checksums, so the folder never pairs one build's description with another build's tables. A CSV the build
    did not write (`videos_with_targets.csv` without `--videos`) is removed rather than left from an earlier build."""
    written = [name for name in OUTPUTS if os.path.exists(os.path.join(stage, name))]
    info["files"] = {name: sha256(os.path.join(stage, name)) for name in written}
    with open(os.path.join(stage, INFO), "w") as f:
        json.dump(info, f, indent=2)
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(out_dir, INFO))
    for name in OUTPUTS:
        if name in written:
            os.replace(os.path.join(stage, name), os.path.join(out_dir, name))
        elif os.path.exists(os.path.join(out_dir, name)):
            os.remove(os.path.join(out_dir, name))
            print(f"[write]  removed {name} of an earlier build (this build has no --videos).")
    os.replace(os.path.join(stage, INFO), os.path.join(out_dir, INFO))


def main(argv=None):
    args = parse_args(argv)
    ensure_outside_repo(args.out_dir, "--out-dir")
    os.makedirs(args.out_dir, exist_ok=True)
    with build_lock(args.out_dir):
        stage = tempfile.mkdtemp(prefix=".staging-", dir=args.out_dir)
        try:
            build(args, stage)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def build(args, stage):
    reports = read_reports(args.reports, args)
    pacs = pd.read_csv(args.pacs, dtype=str, usecols=[args.pacs_accession_col, args.pacs_study_col, args.pacs_patient_col])
    linked = link_studies(reports, pacs, args)
    reasons = args.bicuspid_negative_reasons
    keep, conflict = args.bicuspid_keep_bav_patient_masked, args.bicuspid_mask_conflict_patients
    masked_by = [value for value, on in zip(MASKED_BY, (keep, conflict)) if on]
    targets = derive(linked, reasons, keep, conflict)
    table = pd.concat([linked[["study_id", "accession"]].reset_index(drop=True), targets.reset_index(drop=True)], axis=1)
    # Not a target: 1 for a bicuspid patient who also has a tricuspid or denied report, for a sensitivity analysis
    # that drops those studies.
    table["bav_patient_conflict"] = labels_flag(linked["bav_patient_conflict"]).astype(int).to_numpy()
    rule = bicuspid_rule(linked, reasons, keep, conflict)
    if reasons:
        # Not a target: the reason of a bicuspid_av set to 0 by --bicuspid-negative-reasons, empty for every other
        # study, so a scoring can tell these negatives from the stated ones.
        table["bicuspid_av_default_reason"] = rule["default_reason"].to_numpy()
        print(f"[bicuspid] masked studies set to 0 (tricuspid) for reasons {list(reasons)}: "
              f"{int(table.bicuspid_av_default_reason.notna().sum())}.")
    if masked_by:
        # Not a target: why the rule left a bicuspid_av empty (a value of MASKED_BY), empty for every other study.
        table["bicuspid_av_masked_by"] = rule["masked_by"].to_numpy()
        print(f"[bicuspid] studies kept or made empty: {table.bicuspid_av_masked_by.value_counts().to_dict()}.")
    before = pd.Series(rule["before_conflict"].to_numpy(), index=table["study_id"])
    reason = pd.Series(linked["bav_label_reason"].astype("string").to_numpy(), index=table["study_id"])
    always = [r for r in ALWAYS_MASKED_BAV_REASONS if (reason == r).any()]   # labels v2.1 only

    def rule_counts(rows, study_col):
        counts = {"converted_studies": default_counts(rows, reasons)} if reasons else {}
        if masked_by:
            counts["kept_empty_studies"] = masked_counts(rows, masked_by)
        if conflict:
            counts["conflict_studies"] = conflict_counts(
                rows.loc[rows.bicuspid_av_masked_by == "conflict_patient", study_col].map(before))
        if always:
            given = rows[study_col].map(reason).value_counts()
            counts["always_masked_studies"] = {**{r: int(given.get(r, 0)) for r in always},
                                               "total": int(sum(given.get(r, 0) for r in always))}
        return counts
    table.to_csv(os.path.join(stage, "study_targets.csv"), index=False)
    print(f"[write]  study_targets.csv: {len(table)} studies, {len(TASKS)} targets.")
    info = {"targets": describe(table), "tasks": TASKS, "classes": CLASSES, "units": UNITS,
            "sources": {"reports": os.path.basename(args.reports), "pacs": os.path.basename(args.pacs)}}
    if "labels_v2_version" in linked.columns:
        info["sources"]["labels_v2_version"] = sorted(linked["labels_v2_version"].dropna().astype(str).unique())
    if reasons or masked_by:
        info["bicuspid_av_rule"] = {"negative_reasons": list(reasons),
                                    "masked_reasons": [r for r in MASKED_BAV_REASONS if r not in reasons]}
        if masked_by:
            info["bicuspid_av_rule"].update(keep_bav_patient_masked=keep, mask_conflict_patients=conflict)
        if always:
            info["bicuspid_av_rule"]["always_masked_reasons"] = always
        info["bicuspid_av_rule"]["rule"] = bicuspid_rule_text(reasons, keep, conflict)
        info["bicuspid_av_rule"].update(rule_counts(table, "study_id"))

    if args.videos:
        videos = pd.read_csv(args.videos)
        videos = videos.assign(**{args.study_col: normalize_id(videos[args.study_col])})
        merged = videos.merge(table.drop(columns=["accession"]), left_on=args.study_col, right_on="study_id", how="left")
        if "study_id" != args.study_col:
            merged = merged.drop(columns=["study_id"])
        with_targets = merged[list(TASKS)].notna().any(axis=1)
        print(f"[videos] {len(videos)} videos in {videos[args.study_col].nunique()} studies; "
              f"{int(with_targets.sum())} videos ({merged.loc[with_targets, args.study_col].nunique()} studies) have at least one target.")
        merged.to_csv(os.path.join(stage, "videos_with_targets.csv"), index=False)
        per_study = merged.drop_duplicates(args.study_col)
        if args.split_col in per_study.columns:
            info["splits"] = {str(split): describe(rows) for split, rows in per_study.groupby(args.split_col)}
            if reasons or masked_by:
                per_split = {str(split): rule_counts(rows, args.study_col)
                             for split, rows in per_study.groupby(args.split_col)}
                for key in rule_counts(table, "study_id"):
                    info["bicuspid_av_rule"][f"{key}_per_split"] = {split: c[key] for split, c in per_split.items()}
        else:
            info["splits"] = {"all": describe(per_study)}
    publish(stage, args.out_dir, info)
    print(f"[write]  {INFO}, in {args.out_dir}")


if __name__ == "__main__":
    main()
