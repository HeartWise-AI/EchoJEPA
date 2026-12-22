# tests/data/test_make_study_targets.py

"""`data/make_study_targets.py`: the target rules on a few hand-made report rows, the PACS link,
the join onto videos.csv and the per-split report."""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO, "data") not in sys.path:
    sys.path.append(os.path.join(REPO, "data"))
import make_study_targets as mst  # noqa: E402

REPORT_COLUMNS = [
    "Visually Estimated EF", "IVS Diastole Thickness (2D)", "LVIW Diastolic Thickness (2D)", "LVID Diastole (2D)",
    "LVID Systole (2D)", "RV Basal Diastolic Dimension", "LA Volume Index (BP MOD) DuBois", "LA Dimension",
    "AV Peak Velocity", "AV Mean Gradient", "AV Area (Cont Eq VTI)", "TR Peak Velocity",
    "[MeasurementsDoppler]_[LVOTPeakVelocity]", "Referring MR Grade", "Referring TR Grade", "Referring AR Grade",
    "Referring PR Grade", "MHI VD fonction systolique", "RV Systolic Pressure", "LVOT Diameter", "TAPSE",
    "TV Lateral Ann s' Velocity", "MV E/e' (Lateral)", "MV E/e' (Septal)", "Sinus of Valsalva Diameter",
    "IVC Diameter (Exp 2D)", "RA Pressure", "MV Area (Cont Eq VTI)", "MV Mean Gradient", "MV PHT",
    "Pericardium findings", "MHI VG Fonction diastolique", "Aortic valve findings", "Report conclusions findings",
]


# Report labels v2 of a report with no aortic valve text and no pericardial statement: every label empty.
NO_LABELS = {"bav_label": np.nan, "bav_label_reason": "no_av_text", "bav_patient_conflict": False,
             "pe_class3": np.nan, "pe_significant": np.nan, "pe_present": np.nan, "labels_v2_version": "v-test"}


def report(**values):
    row = {c: np.nan for c in REPORT_COLUMNS}
    row["MHI VD fonction systolique"] = -1
    row.update(NO_LABELS)
    row.update(values)
    return row


def effusion(cls):
    """The v2 effusion columns of one report, from its class (0, 1, 2 or None)."""
    if cls is None:
        return {"pe_class3": np.nan, "pe_significant": np.nan, "pe_present": np.nan}
    return {"pe_class3": float(cls), "pe_significant": float(cls == 2), "pe_present": float(cls >= 1)}


class TestRules(unittest.TestCase):

    def test_grades_and_classes(self):
        g = mst.grade(pd.Series(["0.5", "Trace", "2", "4.0", "sévère", "2022-01-04 00:00:00", "7", None]))
        self.assertEqual([x if not np.isnan(x) else None for x in g], [0.5, 0.5, 2.0, 4.0, 4.0, None, None, None])
        classes = mst.regurg_class(g)
        self.assertEqual(classes[:5].tolist(), [2, 2, 1, 1, 1])
        self.assertTrue(np.isnan(classes[5]))

    def test_targets_on_a_sick_and_a_normal_study(self):
        rows = pd.DataFrame([
            report(**{"Visually Estimated EF": 30, "IVS Diastole Thickness (2D)": 1.4, "LVIW Diastolic Thickness (2D)": 1.3,
                      "LVID Diastole (2D)": 6.5, "RV Basal Diastolic Dimension": 5.1,
                      "LA Volume Index (BP MOD) DuBois": 0.045, "AV Peak Velocity": 420, "AV Mean Gradient": 45,
                      "AV Area (Cont Eq VTI)": 0.8, "TR Peak Velocity": 320, "Referring MR Grade": "3",
                      "Referring TR Grade": "0.5", "Referring AR Grade": "Trace", "Referring PR Grade": "1",
                      "MHI VD fonction systolique": 2, "RV Systolic Pressure": 55, "RA Pressure": 15,
                      "MV Area (Cont Eq VTI)": 1.2, "MV PHT": 0.2, **effusion(2),
                      "bav_label": 1.0, "bav_label_reason": "bav_patient",
                      "MHI VG Fonction diastolique": "Grade 3", "[MeasurementsDoppler]_[LVOTPeakVelocity]": 250}),
            report(**{"Visually Estimated EF": 62, "IVS Diastole Thickness (2D)": 0.9, "LVIW Diastolic Thickness (2D)": 0.9,
                      "LVID Diastole (2D)": 4.6, "RV Basal Diastolic Dimension": 3.4, "LA Dimension": 3.8,
                      "AV Peak Velocity": 130, "Referring MR Grade": "0.5", "Referring TR Grade": "1",
                      "Referring AR Grade": "0", "Referring PR Grade": "0.5", "MHI VD fonction systolique": 0,
                      "RV Systolic Pressure": 25, "RA Pressure": 3, **effusion(0),
                      "bav_label": 0.0, "bav_label_reason": "negative",
                      "MHI VG Fonction diastolique": "Grade 0", "[MeasurementsDoppler]_[LVOTPeakVelocity]": 95}),
            report(),
        ])
        t = mst.derive(rows)
        sick, normal, empty = t.iloc[0], t.iloc[1], t.iloc[2]
        self.assertEqual(sick[["reduced_ef_40", "lvef_le_45", "lvh_any", "lvh_modsev", "rv_dysfunction", "rv_dilated",
                               "rap_elevated", "lvot_obstruction", "mv_stenosis", "as_present", "as_severe", "mr_modsev",
                               "tr_modsev", "ar_modsev", "pr_modsev", "pericardial_effusion_significant",
                               "pericardial_effusion_present", "bicuspid_av", "shd_composite"]].tolist(),
                         [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(sick["pericardial_effusion"], mst.EFFUSION["significant"])
        self.assertEqual(sick[["lv_systolic_function", "lv_size", "rv_size", "la_size", "lv_diastolic_function",
                               "av_stenosis", "mr_grade", "tr_grade", "ar_grade"]].tolist(),
                         [mst.THREE_WAY["modsev"], mst.THREE_WAY["modsev"], mst.THREE_WAY["modsev"],
                          mst.THREE_WAY["modsev"], mst.DIASTOLIC["modsev"], mst.AV_STENOSIS["severe"],
                          mst.REGURG["modsev"], mst.REGURG["none_trace"], mst.REGURG["none_trace"]])
        self.assertAlmostEqual(sick["lavi"], 45.0)
        self.assertAlmostEqual(sick["av_peak_velocity"], 4.2)
        self.assertEqual(normal[["reduced_ef_40", "lvh_any", "rv_dysfunction", "rv_dilated", "rap_elevated",
                                 "lvot_obstruction", "as_present", "mr_modsev", "pericardial_effusion",
                                 "pericardial_effusion_significant", "pericardial_effusion_present", "bicuspid_av",
                                 "shd_composite"]].tolist(), [0] * 13)
        self.assertTrue(np.isnan(normal["mv_stenosis"]))  # no mitral measurement: undecidable.
        self.assertEqual(normal[["lv_systolic_function", "lv_size", "rv_size", "la_size", "lv_diastolic_function",
                                 "av_stenosis", "mr_grade", "tr_grade"]].tolist(),
                         [mst.THREE_WAY["normal"], mst.THREE_WAY["normal"], mst.THREE_WAY["normal"],
                          mst.THREE_WAY["normal"], mst.DIASTOLIC["normal"], mst.AV_STENOSIS["none"],
                          mst.REGURG["none_trace"], mst.REGURG["mild"]])
        self.assertTrue(empty[list(mst.TASKS)].isna().all())
        self.assertEqual(set(mst.TASKS), set(t.columns))


class TestLabelsV2(unittest.TestCase):
    """`bicuspid_av` and the pericardial effusion targets, read from the report labels v2 columns."""

    def derive(self, rows):
        return mst.derive(pd.DataFrame([report(**row) for row in rows]))

    def test_the_labels_are_read_as_they_are(self):
        t = self.derive([
            {"bav_label": 1.0, "bav_label_reason": "bav_patient", "bav_patient_conflict": True, **effusion(2)},
            {"bav_label": 0.0, "bav_label_reason": "negative", **effusion(1)},
            {"bav_label_reason": "prosthesis", **effusion(0)},
            {"bav_label_reason": "uncertain_only", **effusion(None)},
            {"bav_label_reason": "no_av_text"},
        ])
        same = lambda column, expected: self.assertEqual(  # noqa: E731
            [None if np.isnan(x) else x for x in t[column]], expected)
        same("bicuspid_av", [1.0, 0.0, None, None, None])
        same("pericardial_effusion", [2.0, 1.0, 0.0, None, None])
        same("pericardial_effusion_significant", [1.0, 0.0, 0.0, None, None])
        same("pericardial_effusion_present", [1.0, 1.0, 0.0, None, None])
        self.assertEqual(mst.TASKS["pericardial_effusion"], "classification")
        self.assertEqual(mst.CLASSES["pericardial_effusion"],
                         {"none": 0, "present_not_significant": 1, "significant": 2})

    def test_labels_as_text_from_a_csv(self):
        t = self.derive([{"bav_label": "1.0", "bav_label_reason": "bav_patient", "bav_patient_conflict": "True",
                          "pe_class3": "1", "pe_significant": "0", "pe_present": "1.0"}])
        self.assertEqual(t[["bicuspid_av", "pericardial_effusion", "pericardial_effusion_present"]].iloc[0].tolist(),
                         [1.0, 1.0, 1.0])

    def test_an_export_without_the_labels_is_refused(self):
        rows = pd.DataFrame([report()]).drop(columns=["bav_label", "pe_class3"])
        with self.assertRaisesRegex(ValueError, "labels_v2"):
            mst.derive(rows)

    def test_unexpected_or_inconsistent_labels_stop_the_build(self):
        cases = [
            ({"bav_label_reason": "tricuspid"}, "do not know"),
            ({"bav_label_reason": None}, "do not know"),
            ({"bav_label": 1.0, "bav_label_reason": "negative"}, "disagrees with bav_label_reason"),
            ({"bav_label": 0.0, "bav_label_reason": "prosthesis"}, "disagrees with bav_label_reason"),
            ({"bav_label": 2.0, "bav_label_reason": "bav_patient"}, "disagrees with bav_label_reason"),
            ({"bav_label": "yes", "bav_label_reason": "bav_patient"}, "not numbers"),
            ({"pe_class3": 3.0, "pe_significant": 1.0, "pe_present": 1.0}, "other than 0, 1, 2"),
            ({**effusion(1), "pe_significant": 1.0}, "pe_significant disagrees"),
            ({**effusion(2), "pe_present": 0.0}, "pe_present disagrees"),
            ({**effusion(None), "pe_present": 0.0}, "pe_present disagrees"),
            ({"bav_patient_conflict": "maybe"}, "other than True and False"),
            ({"bav_patient_conflict": None}, "other than True and False"),
        ]
        for row, message in cases:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, message):
                    self.derive([row])

    def test_outputs(self):
        bav = {"bav_label": 1.0, "bav_label_reason": "bav_patient", "bav_patient_conflict": True, **effusion(2)}
        negative = {"bav_label": 0.0, "bav_label_reason": "negative", **effusion(0), "pe_evidence": "text"}
        reports = pd.DataFrame([
            {"AccessionNumber": "RA1", "Dossier": "123", **report(**{"Visually Estimated EF": 35, **bav})},
            {"AccessionNumber": "RA2", "Dossier": "456", **report(**{"Visually Estimated EF": 60, **negative})},
        ])
        pacs = pd.DataFrame({"AccessionNumber": ["RA1", "RA2"], "StudyInstanceUID": ["1.2.1", "1.2.2"],
                             "PatientID": ["123", "456"]})
        with tempfile.TemporaryDirectory() as tmp:
            r, p, out = os.path.join(tmp, "reports.csv"), os.path.join(tmp, "pacs.csv"), os.path.join(tmp, "out")
            reports.to_csv(r, index=False)
            pacs.to_csv(p, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                mst.main(["--reports", r, "--pacs", p, "--out-dir", out])
            table = pd.read_csv(os.path.join(out, "study_targets.csv"), dtype={"study_id": str})
            with open(os.path.join(out, "targets_info.json")) as f:
                info = json.load(f)
        self.assertEqual(list(table.columns[-4:]), ["bicuspid_av", "pericardial_effusion_significant",
                                                    "pericardial_effusion_present", "bav_patient_conflict"])
        self.assertEqual(table.bav_patient_conflict.tolist(), [1, 0])
        self.assertEqual(table.pericardial_effusion.tolist(), [2.0, 0.0])
        self.assertFalse([c for c in table.columns if "evidence" in c or c.startswith(("pe_", "bav_label"))])
        self.assertEqual(info["sources"]["labels_v2_version"], ["v-test"])
        self.assertEqual(info["targets"]["pericardial_effusion"]["classes"],
                         {"none": 1, "present_not_significant": 0, "significant": 1})
        self.assertEqual(info["targets"]["bicuspid_av"]["prevalence"], 0.5)


def build_outputs(tmp, name, rows, splits, extra=()):
    """`main` on one report, one study, one patient and one video per row of `rows`; its `targets_info.json` and the
    bytes of its CSVs."""
    n = len(rows)
    reports = pd.DataFrame([{"AccessionNumber": f"RA{i}", "Dossier": f"{i + 1}", **report(**row)}
                            for i, row in enumerate(rows)])
    pacs = pd.DataFrame({"AccessionNumber": [f"RA{i}" for i in range(n)],
                         "StudyInstanceUID": [f"1.2.{i}" for i in range(n)], "PatientID": [str(i + 1) for i in range(n)]})
    videos = pd.DataFrame({"video_path": [f"/v/{i}.mp4" for i in range(n)], "study_id": [f"1.2.{i}" for i in range(n)],
                           "split": splits})
    r, p, v = (os.path.join(tmp, f) for f in ("reports.csv", "pacs.csv", "videos.csv"))
    reports.to_csv(r, index=False)
    pacs.to_csv(p, index=False)
    videos.to_csv(v, index=False)
    out = os.path.join(tmp, name)
    with contextlib.redirect_stdout(io.StringIO()):
        mst.main(["--reports", r, "--pacs", p, "--videos", v, "--out-dir", out, *extra])
    with open(os.path.join(out, "targets_info.json")) as f:
        info = json.load(f)
    files = {}
    for output in mst.OUTPUTS:
        with open(os.path.join(out, output), "rb") as f:
            files[output] = f.read()
    return info, files


class TestBicuspidNegativeReasons(unittest.TestCase):
    """`--bicuspid-negative-reasons`: masked bicuspid studies of the named reasons become 0 (tricuspid)."""

    ROWS = [{"bav_label": 1.0, "bav_label_reason": "bav_patient", "bav_patient_conflict": True},
            {"bav_label": 0.0, "bav_label_reason": "negative"},
            {"bav_label_reason": "prosthesis"},
            {"bav_label_reason": "uncertain_only"},
            {"bav_label_reason": "no_av_text"}]

    def bicuspid(self, reasons=()):
        t = mst.derive(pd.DataFrame([report(**row) for row in self.ROWS]), reasons)
        return [None if np.isnan(x) else x for x in t["bicuspid_av"]]

    def build(self, tmp, name, extra=()):
        return build_outputs(tmp, name, self.ROWS, ["train", "train", "train", "val", "val"], extra)

    def test_the_default_masks_as_the_labelling_does(self):
        self.assertEqual(self.bicuspid(), [1.0, 0.0, None, None, None])
        self.assertEqual(mst.parse_args(["--reports", "r", "--pacs", "p", "--out-dir", "o"]).bicuspid_negative_reasons, ())

    def test_each_reason_becomes_negative(self):
        for i, reason in enumerate(mst.MASKED_BAV_REASONS):
            with self.subTest(reason=reason):
                expected = [1.0, 0.0, None, None, None]
                expected[2 + i] = 0.0
                self.assertEqual(self.bicuspid((reason,)), expected)
        self.assertEqual(mst.MASKED_BAV_REASONS, ("prosthesis", "uncertain_only", "no_av_text"))

    def test_a_subset_and_all_reasons(self):
        self.assertEqual(self.bicuspid(("uncertain_only", "no_av_text")), [1.0, 0.0, None, 0.0, 0.0])
        self.assertEqual(self.bicuspid(mst.MASKED_BAV_REASONS), [1.0, 0.0, 0.0, 0.0, 0.0])

    def test_positives_and_stated_negatives_never_change(self):
        t = mst.derive(pd.DataFrame([report(**row) for row in self.ROWS[:2]] * 3), mst.MASKED_BAV_REASONS)
        self.assertEqual(t["bicuspid_av"].tolist(), [1.0, 0.0] * 3)

    def test_the_option_is_parsed_and_checked(self):
        parse = lambda text: mst.parse_args(  # noqa: E731
            ["--reports", "r", "--pacs", "p", "--out-dir", "o", "--bicuspid-negative-reasons", text])
        self.assertEqual(parse("no_av_text, prosthesis").bicuspid_negative_reasons, ("prosthesis", "no_av_text"))
        self.assertEqual(parse("no_av_text,uncertain_only,prosthesis").bicuspid_negative_reasons,
                         mst.MASKED_BAV_REASONS)
        for bad in ("negative", "bav_patient", "tricuspid", "no_av_text,typo"):
            with self.subTest(bad=bad):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse(bad)

    def test_the_outputs_record_the_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            info_default, files_default = self.build(tmp, "default")
            info, files = self.build(tmp, "rule", ["--bicuspid-negative-reasons", "uncertain_only,no_av_text"])
            table = pd.read_csv(io.BytesIO(files["study_targets.csv"]), dtype={"study_id": str})
            videos = pd.read_csv(io.BytesIO(files["videos_with_targets.csv"]), dtype={"study_id": str})
            plain = pd.read_csv(io.BytesIO(files_default["study_targets.csv"]), dtype={"study_id": str})
        self.assertNotIn("bicuspid_av_rule", info_default)
        self.assertNotIn("bicuspid_av_default_reason", plain.columns)
        self.assertEqual(table.bicuspid_av.fillna(-1).tolist(), [1.0, 0.0, -1, 0.0, 0.0])
        self.assertEqual(table.bicuspid_av_default_reason.fillna("").tolist(), ["", "", "", "uncertain_only", "no_av_text"])
        self.assertEqual(videos.bicuspid_av_default_reason.fillna("").tolist(), ["", "", "", "uncertain_only", "no_av_text"])
        # Everything else is the default build's.
        pd.testing.assert_frame_equal(table.drop(columns=["bicuspid_av", "bicuspid_av_default_reason"]),
                                      plain.drop(columns=["bicuspid_av"]))
        rule = info["bicuspid_av_rule"]
        self.assertEqual(rule["negative_reasons"], ["uncertain_only", "no_av_text"])
        self.assertEqual(rule["masked_reasons"], ["prosthesis"])
        self.assertEqual(rule["converted_studies"], {"uncertain_only": 1, "no_av_text": 1, "total": 2})
        self.assertEqual(rule["converted_studies_per_split"],
                         {"train": {"uncertain_only": 0, "no_av_text": 0, "total": 0},
                          "val": {"uncertain_only": 1, "no_av_text": 1, "total": 2}})
        self.assertEqual(info["targets"]["bicuspid_av"]["n"], 4)
        self.assertEqual(info_default["targets"]["bicuspid_av"]["n"], 2)


class TestBicuspidPatientMasks(unittest.TestCase):
    """`--bicuspid-keep-bav-patient-masked` and `--bicuspid-mask-conflict-patients`: which studies stay or become
    empty, `bicuspid_av_masked_by` and the counts of `bicuspid_av_rule`."""

    BAV, CONFLICT = {"bav_patient": True}, {"bav_patient": True, "bav_patient_conflict": True}
    ROWS = [{"bav_label": 1.0, "bav_label_reason": "bav_patient", **CONFLICT},      # 0 conflict positive
            {"bav_label": 1.0, "bav_label_reason": "bav_patient", **BAV},           # 1 positive
            {"bav_label": 0.0, "bav_label_reason": "negative", "bav_patient": False},
            {"bav_label_reason": "prosthesis", **CONFLICT},                         # 3 conflict prosthesis
            {"bav_label_reason": "no_av_text", **BAV},                              # 4 bicuspid patient, no text
            {"bav_label_reason": "uncertain_only", "bav_patient": False},
            {"bav_label_reason": "no_av_text", "bav_patient": False},
            {"bav_label_reason": "prosthesis", "bav_patient": False},
            {"bav_label_reason": "no_av_text", **CONFLICT}]                         # 8 conflict, no text
    SPLITS = ["train"] * 5 + ["val"] * 4
    REASONS = ["--bicuspid-negative-reasons", "uncertain_only,no_av_text"]
    KEEP, MASK = ["--bicuspid-keep-bav-patient-masked"], ["--bicuspid-mask-conflict-patients"]

    def rule(self, reasons=(), keep=False, conflict=False, rows=None):
        r = mst.bicuspid_rule(pd.DataFrame([report(**row) for row in rows or self.ROWS]), reasons, keep, conflict)
        return {c: [None if pd.isna(x) else x for x in r[c]] for c in r.columns}

    def build(self, tmp, name, extra=()):
        info, files = build_outputs(tmp, name, self.ROWS, self.SPLITS, extra)
        tables = {f: pd.read_csv(io.BytesIO(b), dtype={"study_id": str}) for f, b in files.items()}
        return info, files, tables

    def test_keep_bav_patient_masked(self):
        r = self.rule(("uncertain_only", "no_av_text"), keep=True)
        self.assertEqual(r["bicuspid_av"], [1.0, 1.0, 0.0, None, None, 0.0, 0.0, None, None])
        self.assertEqual(r["masked_by"], [None] * 4 + ["bav_patient", None, None, None, "bav_patient"])
        self.assertEqual(r["default_reason"], [None] * 5 + ["uncertain_only", "no_av_text", None, None])
        # Without the option the bicuspid patient's no_av_text studies become 0.
        r = self.rule(("uncertain_only", "no_av_text"))
        self.assertEqual(r["bicuspid_av"], [1.0, 1.0, 0.0, None, 0.0, 0.0, 0.0, None, 0.0])
        self.assertEqual(r["masked_by"], [None] * 9)

    def test_mask_conflict_patients_alone(self):
        r = self.rule(conflict=True)
        self.assertEqual(r["bicuspid_av"], [None, 1.0, 0.0] + [None] * 6)
        self.assertEqual(r["masked_by"], ["conflict_patient", None, None, "conflict_patient"] + [None] * 4
                         + ["conflict_patient"])
        self.assertEqual(r["before_conflict"], [1.0, 1.0, 0.0] + [None] * 6)

    def test_conflict_comes_last_and_wins(self):
        for keep in (False, True):
            with self.subTest(keep=keep):
                r = self.rule(("uncertain_only", "no_av_text"), keep=keep, conflict=True)
                self.assertEqual(r["bicuspid_av"], [None, 1.0, 0.0, None, None if keep else 0.0, 0.0, 0.0, None, None])
                self.assertEqual(r["masked_by"], ["conflict_patient", None, None, "conflict_patient",
                                                  "bav_patient" if keep else None, None, None, None, "conflict_patient"])
                # The default reason only for the studies that end at 0, not for row 8 that the conflict step empties.
                self.assertEqual(r["default_reason"], [None] * 4 + [None if keep else "no_av_text", "uncertain_only",
                                                                    "no_av_text", None, None])
                self.assertEqual(r["before_conflict"][8], None if keep else 0.0)

    def test_derive_uses_the_rule(self):
        rows = pd.DataFrame([report(**row) for row in self.ROWS])
        t = mst.derive(rows, ("uncertain_only", "no_av_text"), True, True)
        self.assertEqual(t["bicuspid_av"].fillna(-1).tolist(), [-1, 1.0, 0.0, -1, -1, 0.0, 0.0, -1, -1])
        self.assertEqual(mst.derive(rows)["bicuspid_av"].fillna(-1).tolist(), [1.0, 1.0, 0.0] + [-1] * 6)

    def test_bav_patient_is_needed_only_by_keep(self):
        rows = [{k: v for k, v in row.items() if k != "bav_patient"} for row in self.ROWS]
        self.assertEqual(self.rule(("uncertain_only", "no_av_text"), conflict=True, rows=rows)["bicuspid_av"],
                         [None, 1.0, 0.0, None, 0.0, 0.0, 0.0, None, None])
        with self.assertRaisesRegex(ValueError, "no bav_patient"):
            self.rule(("no_av_text",), keep=True, rows=rows)
        bad = [({"bav_label": 1.0, "bav_label_reason": "bav_patient", "bav_patient": False}, "disagrees"),
               ({"bav_label_reason": "uncertain_only", "bav_patient": True}, "disagrees"),
               ({"bav_label": 0.0, "bav_label_reason": "negative", "bav_patient": True}, "disagrees"),
               ({"bav_label_reason": "no_av_text", "bav_patient": False, "bav_patient_conflict": True}, "conflict"),
               ({"bav_label_reason": "no_av_text", "bav_patient": "maybe"}, "other than True and False")]
        for row, message in bad:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, message):
                    self.rule(("no_av_text",), keep=True, rows=[row])

    def test_the_options_are_parsed_and_checked(self):
        parse = lambda *extra: mst.parse_args(["--reports", "r", "--pacs", "p", "--out-dir", "o", *extra])  # noqa: E731
        args = parse()
        self.assertFalse(args.bicuspid_keep_bav_patient_masked or args.bicuspid_mask_conflict_patients)
        self.assertTrue(parse(*self.REASONS, *self.KEEP).bicuspid_keep_bav_patient_masked)
        self.assertTrue(parse(*self.MASK).bicuspid_mask_conflict_patients)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            parse(*self.KEEP)
        self.assertIn("--bicuspid-negative-reasons", stderr.getvalue())

    def test_outputs_without_the_new_options_are_unchanged(self):
        rows = [{k: v for k, v in row.items() if k != "bav_patient"} for row in self.ROWS]
        with tempfile.TemporaryDirectory() as tmp:
            for extra in ((), self.REASONS):
                with self.subTest(extra=extra):
                    info, files, tables = self.build(tmp, "with", extra)
                    info_without, files_without = build_outputs(tmp, "without", rows, self.SPLITS, extra)
                    # The export's bav_patient column changes nothing; neither new column nor key is written.
                    self.assertEqual(files, files_without)
                    self.assertEqual(info, info_without)
                    self.assertNotIn("bicuspid_av_masked_by", tables["study_targets.csv"].columns)
                    self.assertNotIn("bicuspid_av_masked_by", tables["videos_with_targets.csv"].columns)
                    if extra:
                        self.assertEqual(list(info["bicuspid_av_rule"]), ["negative_reasons", "masked_reasons", "rule",
                                                                          "converted_studies",
                                                                          "converted_studies_per_split"])
                        self.assertEqual(info["bicuspid_av_rule"]["rule"],
                                         "bav_label as given; an empty bav_label whose bav_label_reason is one of "
                                         "negative_reasons is 0 (tricuspid); the other masked reasons stay empty. "
                                         "Positives and stated negatives are unchanged.")
                    else:
                        self.assertNotIn("bicuspid_av_rule", info)
                        self.assertNotIn("bicuspid_av_default_reason", tables["study_targets.csv"].columns)

    def test_the_outputs_record_both_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, plain = self.build(tmp, "default")
            info, _, tables = self.build(tmp, "rule3", [*self.REASONS, *self.KEEP, *self.MASK])
        table, videos = tables["study_targets.csv"], tables["videos_with_targets.csv"]
        self.assertEqual(table.bicuspid_av.fillna(-1).tolist(), [-1, 1.0, 0.0, -1, -1, 0.0, 0.0, -1, -1])
        masked_by = ["conflict_patient", "", "", "conflict_patient", "bav_patient", "", "", "", "conflict_patient"]
        default_reason = [""] * 5 + ["uncertain_only", "no_av_text", "", ""]
        for t in (table, videos):
            self.assertEqual(t.bicuspid_av_masked_by.fillna("").tolist(), masked_by)
            self.assertEqual(t.bicuspid_av_default_reason.fillna("").tolist(), default_reason)
            self.assertEqual(list(t.columns[-3:]), ["bav_patient_conflict", "bicuspid_av_default_reason",
                                                    "bicuspid_av_masked_by"])
        # Not targets: everything else is the default build's.
        self.assertNotIn("bicuspid_av_masked_by", info["targets"])
        pd.testing.assert_frame_equal(
            table.drop(columns=["bicuspid_av", "bicuspid_av_default_reason", "bicuspid_av_masked_by"]),
            plain["study_targets.csv"].drop(columns=["bicuspid_av"]))
        rule = info["bicuspid_av_rule"]
        self.assertEqual(list(rule), ["negative_reasons", "masked_reasons", "keep_bav_patient_masked",
                                      "mask_conflict_patients", "rule", "converted_studies", "kept_empty_studies",
                                      "conflict_studies", "converted_studies_per_split", "kept_empty_studies_per_split",
                                      "conflict_studies_per_split"])
        self.assertEqual((rule["keep_bav_patient_masked"], rule["mask_conflict_patients"]), (True, True))
        self.assertIn("bav_patient_conflict", rule["rule"])
        self.assertIn("bicuspid_av_masked_by bav_patient", rule["rule"])
        self.assertEqual(rule["converted_studies"], {"uncertain_only": 1, "no_av_text": 1, "total": 2})
        self.assertEqual(rule["kept_empty_studies"], {"bav_patient": 1, "conflict_patient": 3, "total": 4})
        self.assertEqual(rule["conflict_studies"], {"was_1": 1, "was_0": 0, "was_empty": 2, "total": 3})
        self.assertEqual(rule["converted_studies_per_split"],
                         {"train": {"uncertain_only": 0, "no_av_text": 0, "total": 0},
                          "val": {"uncertain_only": 1, "no_av_text": 1, "total": 2}})
        self.assertEqual(rule["kept_empty_studies_per_split"],
                         {"train": {"bav_patient": 1, "conflict_patient": 2, "total": 3},
                          "val": {"bav_patient": 0, "conflict_patient": 1, "total": 1}})
        self.assertEqual(rule["conflict_studies_per_split"],
                         {"train": {"was_1": 1, "was_0": 0, "was_empty": 1, "total": 2},
                          "val": {"was_1": 0, "was_0": 0, "was_empty": 1, "total": 1}})
        self.assertEqual(info["targets"]["bicuspid_av"]["n"], 4)
        self.assertEqual(info["splits"]["val"]["bicuspid_av"]["n"], 2)

    def test_the_outputs_record_conflict_alone_and_with_negative_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            info, _, tables = self.build(tmp, "conflict", self.MASK)
            info_both, _, tables_both = self.build(tmp, "conflict_reasons", [*self.REASONS, *self.MASK])
        table = tables["study_targets.csv"]
        self.assertNotIn("bicuspid_av_default_reason", table.columns)
        self.assertEqual(table.bicuspid_av.fillna(-1).tolist(), [-1, 1.0, 0.0] + [-1] * 6)
        rule = info["bicuspid_av_rule"]
        self.assertEqual(list(rule), ["negative_reasons", "masked_reasons", "keep_bav_patient_masked",
                                      "mask_conflict_patients", "rule", "kept_empty_studies", "conflict_studies",
                                      "kept_empty_studies_per_split", "conflict_studies_per_split"])
        self.assertEqual((rule["negative_reasons"], rule["masked_reasons"]), ([], list(mst.MASKED_BAV_REASONS)))
        self.assertEqual((rule["keep_bav_patient_masked"], rule["mask_conflict_patients"]), (False, True))
        self.assertEqual(rule["kept_empty_studies"], {"conflict_patient": 3, "total": 3})
        self.assertEqual(rule["conflict_studies"], {"was_1": 1, "was_0": 0, "was_empty": 2, "total": 3})
        # With the negative reasons and no keep, the bicuspid patient's no_av_text study is 0 and row 8 was 0.
        both = tables_both["study_targets.csv"]
        self.assertEqual(both.bicuspid_av.fillna(-1).tolist(), [-1, 1.0, 0.0, -1, 0.0, 0.0, 0.0, -1, -1])
        self.assertEqual(both.bicuspid_av_default_reason.fillna("").tolist(),
                         [""] * 4 + ["no_av_text", "uncertain_only", "no_av_text", "", ""])
        self.assertEqual(info_both["bicuspid_av_rule"]["converted_studies"],
                         {"uncertain_only": 1, "no_av_text": 2, "total": 3})
        self.assertEqual(info_both["bicuspid_av_rule"]["conflict_studies"],
                         {"was_1": 1, "was_0": 1, "was_empty": 1, "total": 3})
        self.assertEqual(info_both["bicuspid_av_rule"]["conflict_studies_per_split"]["val"],
                         {"was_1": 0, "was_0": 1, "was_empty": 0, "total": 1})


class TestAlwaysMaskedReasons(unittest.TestCase):
    """Labels v2.1 reasons `ross` and `transplant`: always empty, never a `--bicuspid-negative-reasons` choice; an
    export without them builds as before."""

    BAV = {"bav_patient": True}
    ROWS = [{"bav_label": 1.0, "bav_label_reason": "bav_patient", **BAV},
            {"bav_label_reason": "ross", **BAV},
            {"bav_label_reason": "transplant", "bav_patient": False},
            {"bav_label_reason": "no_av_text", "bav_patient": False},
            {"bav_label_reason": "no_av_text", **BAV},
            {"bav_label_reason": "prosthesis", "bav_patient": False},
            {"bav_label": 0.0, "bav_label_reason": "negative", "bav_patient": False}]
    SPLITS = ["train"] * 4 + ["val"] * 3
    FINAL = ["--bicuspid-negative-reasons", "uncertain_only,no_av_text", "--bicuspid-keep-bav-patient-masked"]

    def test_the_reasons_are_known_but_not_a_negative_choice(self):
        self.assertEqual(mst.MASKED_BAV_REASONS, ("prosthesis", "uncertain_only", "no_av_text"))
        self.assertEqual(mst.ALWAYS_MASKED_BAV_REASONS, ("ross", "transplant"))
        self.assertTrue(all(np.isnan(mst.BAV_REASONS[r]) for r in mst.ALWAYS_MASKED_BAV_REASONS))
        for reason in mst.ALWAYS_MASKED_BAV_REASONS:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                mst.parse_args(["--reports", "r", "--pacs", "p", "--out-dir", "o", "--bicuspid-negative-reasons", reason])
            with self.assertRaises(ValueError):
                mst.bicuspid_rule(pd.DataFrame([report(**row) for row in self.ROWS]), (reason,))

    def test_they_stay_empty_under_every_option(self):
        r = pd.DataFrame([report(**row) for row in self.ROWS])
        for reasons in [(), ("no_av_text",), mst.MASKED_BAV_REASONS]:
            for keep in ([False, True] if reasons else [False]):
                for conflict in (False, True):
                    t = mst.bicuspid_rule(r, reasons, keep, conflict)
                    self.assertTrue(t.bicuspid_av.iloc[1:3].isna().all(), (reasons, keep, conflict))
                    self.assertTrue(t.default_reason.iloc[1:3].isna().all())
        t = mst.derive(r, ("uncertain_only", "no_av_text"), True, False)
        self.assertEqual(t.bicuspid_av.fillna(-1).tolist(), [1.0, -1, -1, 0.0, -1, -1, 0.0])

    def test_a_reason_must_still_match_its_label(self):
        bad = pd.DataFrame([report(**{"bav_label": 0.0, "bav_label_reason": "ross"})])
        with self.assertRaises(ValueError):
            mst.derive(bad)

    def test_the_final_rule_build_records_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            info, files = build_outputs(tmp, "final", self.ROWS, self.SPLITS, self.FINAL)
        table = pd.read_csv(io.BytesIO(files["study_targets.csv"]), dtype={"study_id": str})
        self.assertEqual(table.bicuspid_av.fillna(-1).tolist(), [1.0, -1, -1, 0.0, -1, -1, 0.0])
        self.assertEqual(table.bicuspid_av_masked_by.fillna("").tolist(), ["", "", "", "", "bav_patient", "", ""])
        rule = info["bicuspid_av_rule"]
        self.assertEqual(rule["masked_reasons"], ["prosthesis"])
        self.assertEqual(rule["always_masked_reasons"], ["ross", "transplant"])
        self.assertEqual(rule["always_masked_studies"], {"ross": 1, "transplant": 1, "total": 2})
        self.assertEqual(rule["always_masked_studies_per_split"],
                         {"train": {"ross": 1, "transplant": 1, "total": 2}, "val": {"ross": 0, "transplant": 0, "total": 0}})

    def test_an_export_without_them_builds_as_before(self):
        rows = [row for row in self.ROWS if row["bav_label_reason"] not in mst.ALWAYS_MASKED_BAV_REASONS]
        with tempfile.TemporaryDirectory() as tmp:
            info, _ = build_outputs(tmp, "v2", rows, ["train"] * 3 + ["val"] * 2, self.FINAL)
        self.assertNotIn("always_masked_reasons", info["bicuspid_av_rule"])
        self.assertFalse(any(k.startswith("always_masked") for k in info["bicuspid_av_rule"]))


class TestReading(unittest.TestCase):

    def test_a_csv_keeps_its_identifiers_as_written(self):
        args = argparse.Namespace(report_accession_col="AccessionNumber", report_patient_col="Dossier")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reports.csv")
            pd.DataFrame({"AccessionNumber": ["001", "002"], "Dossier": ["10", ""]}).to_csv(path, index=False)
            table = mst.read_reports(path, args)
        self.assertEqual(table.AccessionNumber.tolist(), ["001", "002"])
        self.assertEqual(table.Dossier.tolist()[0], "10")


class TestPatientAgreement(unittest.TestCase):
    ARGS = argparse.Namespace(report_accession_col="AccessionNumber", report_patient_col="Dossier",
                              pacs_accession_col="AccessionNumber", pacs_study_col="StudyInstanceUID",
                              pacs_patient_col="PatientID")

    def linked(self, report_id, pacs_id):
        reports = pd.DataFrame({"AccessionNumber": ["1"], "Dossier": [report_id]})
        pacs = pd.DataFrame({"AccessionNumber": ["1"], "StudyInstanceUID": ["1.2.1"], "PatientID": [pacs_id]})
        with contextlib.redirect_stdout(io.StringIO()):
            return len(mst.link_studies(reports, pacs, self.ARGS))

    def test_the_same_patient_links_whatever_the_zeros_in_front(self):
        for report_id, pacs_id in (("10", "10"), ("00010", "10"), ("10", "00010"), ("A1", "A1"), (10.0, "10")):
            with self.subTest(report=report_id, pacs=pacs_id):
                self.assertEqual(self.linked(report_id, pacs_id), 1)

    def test_an_id_that_names_no_one_agrees_with_nothing(self):
        for missing in ("   ", "", "000", "0.0", "-", "''", "UNKNOWN", "unknown", "Inconnu", "N/A", None):
            for report_id, pacs_id in ((missing, missing), (missing, "10"), ("10", missing)):
                with self.subTest(report=report_id, pacs=pacs_id):
                    self.assertEqual(self.linked(report_id, pacs_id), 0)

    def test_another_patient_does_not_link(self):
        self.assertEqual(self.linked("10", "20"), 0)

    def test_zeros_do_not_turn_a_real_id_into_a_placeholder_on_the_other_side(self):
        self.assertEqual(self.linked("0UNKNOWN", "UNKNOWN"), 0)
        self.assertEqual(self.linked("UNKNOWN", "0UNKNOWN"), 0)


class TestOneBuild(unittest.TestCase):
    """The three outputs are published together, under a lock, or not at all."""

    def inputs(self, tmp, ef=35):
        reports = pd.DataFrame([{"AccessionNumber": "RA1", "Dossier": "123",
                                 **report(**{"Visually Estimated EF": ef})}])
        pacs = pd.DataFrame([{"AccessionNumber": "RA1", "StudyInstanceUID": "1.2.1", "PatientID": "123"}])
        videos = pd.DataFrame([{"video_path": "/v/a.mp4", "study_id": "1.2.1", "patient_id": "123", "split": "train"}])
        r, p, v = (os.path.join(tmp, f"{name}_{ef}.csv") for name in ("reports", "pacs", "videos"))
        reports.to_csv(r, index=False)
        pacs.to_csv(p, index=False)
        videos.to_csv(v, index=False)
        return r, p, v

    def run_build(self, out, r, p, v=None):
        argv = ["--reports", r, "--pacs", p, "--out-dir", out] + (["--videos", v] if v else [])
        with contextlib.redirect_stdout(io.StringIO()):
            mst.main(argv)

    def contents(self, out):
        result = {}
        for name in sorted(os.listdir(out)):
            with open(os.path.join(out, name), "rb") as f:
                result[name] = f.read()
        return result

    def test_the_description_names_the_tables_it_belongs_to(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            self.run_build(out, *self.inputs(tmp))
            self.assertEqual(sorted(os.listdir(out)),
                             ["study_targets.csv", "targets_info.json", "videos_with_targets.csv"])
            with open(os.path.join(out, "targets_info.json")) as f:
                files = json.load(f)["files"]
            self.assertEqual(files, {name: mst.sha256(os.path.join(out, name))
                                     for name in ("study_targets.csv", "videos_with_targets.csv")})

    def test_a_build_that_fails_leaves_the_previous_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            self.run_build(out, *self.inputs(tmp))
            before = self.contents(out)
            # Fails after study_targets.csv is staged, before anything is published.
            with mock.patch.object(mst, "describe", side_effect=RuntimeError("stop")):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    self.run_build(out, *self.inputs(tmp, ef=60))
            self.assertEqual(self.contents(out), before)    # no staging folder or lock left behind either

    def test_a_second_build_into_the_same_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            self.run_build(out, *self.inputs(tmp))
            before = self.contents(out)
            lock = os.path.join(out, mst.LOCK)
            open(lock, "w").close()
            with self.assertRaisesRegex(RuntimeError, "another build is writing"):
                self.run_build(out, *self.inputs(tmp, ef=60))
            os.remove(lock)
            self.assertEqual(self.contents(out), before)

    def test_video_targets_of_an_earlier_build_do_not_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            self.run_build(out, *self.inputs(tmp))
            r, p, _ = self.inputs(tmp, ef=60)
            self.run_build(out, r, p)
            self.assertEqual(sorted(os.listdir(out)), ["study_targets.csv", "targets_info.json"])
            with open(os.path.join(out, "targets_info.json")) as f:
                self.assertEqual(list(json.load(f)["files"]), ["study_targets.csv"])


class TestEndToEnd(unittest.TestCase):

    def test_link_join_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = pd.DataFrame([
                {"AccessionNumber": "RA1", "Dossier": "123", **report(**{"Visually Estimated EF": 35})},
                {"AccessionNumber": "RA2", "Dossier": "0456", **report(**{"Visually Estimated EF": 60})},
                {"AccessionNumber": "RA3", "Dossier": "789", **report(**{"Visually Estimated EF": 50})},  # other patient
                {"AccessionNumber": "RA4", "Dossier": "111", **report(**{"Visually Estimated EF": 55})},  # not in PACS
            ])
            pacs = pd.DataFrame([
                {"AccessionNumber": "RA1", "StudyInstanceUID": "1.2.1", "PatientID": "123"},
                {"AccessionNumber": "RA2", "StudyInstanceUID": "1.2.2", "PatientID": "456"},
                {"AccessionNumber": "RA3", "StudyInstanceUID": "1.2.3", "PatientID": "999"},
            ])
            videos = pd.DataFrame([
                {"video_path": "/v/a.mp4", "study_id": "1.2.1", "patient_id": "123", "split": "train", "view": "A4C"},
                {"video_path": "/v/b.mp4", "study_id": "1.2.1", "patient_id": "123", "split": "train", "view": "PLAX"},
                {"video_path": "/v/c.mp4", "study_id": "'1.2.2'", "patient_id": "456", "split": "val", "view": "A4C"},
                {"video_path": "/v/d.mp4", "study_id": "1.2.9", "patient_id": "777", "split": "test", "view": "A2C"},
            ])
            r, p, v = (os.path.join(tmp, n) for n in ("reports.csv", "pacs.csv", "videos.csv"))
            reports.to_csv(r, index=False)
            pacs.to_csv(p, index=False)
            videos.to_csv(v, index=False)
            out = os.path.join(tmp, "out")
            mst.main(["--reports", r, "--pacs", p, "--videos", v, "--out-dir", out])
            studies = pd.read_csv(os.path.join(out, "study_targets.csv"), dtype={"study_id": str})
            self.assertEqual(sorted(studies.study_id), ["1.2.1", "1.2.2"])
            merged = pd.read_csv(os.path.join(out, "videos_with_targets.csv"))
            self.assertEqual(merged.lvef.tolist()[:3], [35.0, 35.0, 60.0])
            self.assertTrue(np.isnan(merged.lvef.iloc[3]))
            with open(os.path.join(out, "targets_info.json")) as f:
                info = json.load(f)
            self.assertEqual(info["splits"]["train"]["reduced_ef_40"]["prevalence"], 1.0)
            self.assertEqual(info["splits"]["val"]["lvef"]["n"], 1)
            self.assertEqual(info["splits"]["test"]["lvef"]["n"], 0)
