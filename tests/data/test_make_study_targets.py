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
