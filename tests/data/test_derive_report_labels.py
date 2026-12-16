# tests/data/test_derive_report_labels.py

"""`data/derive_report_labels.py`: effusion routing, judge majority, the 3 effusion classes, the per-patient BAV
rule and the labels v2.1 Ross / heart transplant masking, on hand-made rows (no API call)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO, "data") not in sys.path:
    sys.path.append(os.path.join(REPO, "data"))
import derive_report_labels as drl  # noqa: E402


class EffusionRouting(unittest.TestCase):
    def test_plain_negatives_skip_the_judge(self):
        self.assertEqual(drl.effusion_input("Pas d'épanchement péricardique.", "")[0], "none")
        self.assertEqual(drl.effusion_input("Péricarde normal.", "Pas d'épanchement péricardique résiduel.")[0], "none")

    def test_anything_else_goes_to_the_judge_scrubbed(self):
        route, t = drl.effusion_input("Épanchement péricardique minime le 2024-01-02.", "")
        self.assertEqual(route, "judge")
        self.assertIn("[date]", t)
        self.assertEqual(drl.effusion_input("Pas d'épanchement péricardique significatif.", "")[0], "judge")

    def test_conclusion_only_keeps_pericardial_sentences(self):
        route, t = drl.effusion_input("", "VG normal. Épanchement péricardique de 15 mm. IM légère.")
        self.assertEqual(route, "judge")
        self.assertIn("15 mm", t)
        self.assertNotIn("VG normal", t)

    def test_nothing_said_is_not_stated(self):
        self.assertEqual(drl.effusion_input("", "VG normal.")[0], "not_stated")


class Majority(unittest.TestCase):
    def test_one_answer_per_run_and_majority_label(self):
        with tempfile.TemporaryDirectory() as d:
            base = {"effusion_present": "yes", "grade_stated": "mild", "haemodynamic_effect": "not_mentioned", "evidence": "e"}
            rows = {1: [dict(base, label=1, max_size_mm=12), dict(base, label=0, max_size_mm=None)],  # duplicate of run 1
                    2: [dict(base, label=0, max_size_mm=None)], 3: [dict(base, label=0, max_size_mm=None)]}
            for k, outs in rows.items():
                with open(Path(d) / f"effusion_judge_run{k}.jsonl", "w") as fh:
                    for o in outs:
                        fh.write(json.dumps({"text_id": "t", "run": k, "out": o}) + "\n")
            m = drl.majority(Path(d) / "effusion_judge_run{}.jsonl")["t"]
            self.assertEqual(m["n_runs"], 3)
            self.assertEqual(m["label"], "0")
            self.assertEqual(m["runs"], "1|0|0")


class EffusionClass(unittest.TestCase):
    def test_three_classes(self):
        self.assertEqual(drl.effusion_class({"label": "1", "effusion_present": "yes"}), 2.0)
        self.assertEqual(drl.effusion_class({"label": "0", "effusion_present": "yes"}), 1.0)
        self.assertEqual(drl.effusion_class({"label": "0", "effusion_present": "no"}), 0.0)


class PatientBav(unittest.TestCase):
    def run_rule(self, rows):
        d = pd.DataFrame(rows, columns=["pid", "date", "definite", "uncertain", "contra", "prosth", "has_text"])
        d["date"] = pd.to_datetime(d["date"])
        return drl.patient_bav_labels(d.pid, d.date, d.definite, d.uncertain, d.contra, d.prosth, d.has_text)

    def test_propagates_until_the_valve_is_replaced(self):
        label, reason, bav, conflict, replaced = self.run_rule([
            ("a", "2015-01-01", False, False, False, False, True),   # before the bicuspid report: still BAV
            ("a", "2016-01-01", True, False, False, False, True),
            ("a", "2018-01-01", False, False, False, True, True),    # replaced
            ("a", "2020-01-01", False, False, False, False, True),   # after replacement, text silent: still masked
        ])
        self.assertEqual(label.tolist()[:2], [1.0, 1.0])
        self.assertTrue(np.isnan(label.iloc[2]) and np.isnan(label.iloc[3]))
        self.assertEqual(reason.tolist(), ["bav_patient", "bav_patient", "prosthesis", "prosthesis"])

    def test_no_text_is_masked_for_positives_and_negatives(self):
        label, reason, *_ = self.run_rule([("a", "2008-01-01", False, False, False, False, False),
                                           ("a", "2016-01-01", True, False, False, False, True),
                                           ("b", "2008-01-01", False, False, False, False, False)])
        self.assertTrue(np.isnan(label.iloc[0]) and np.isnan(label.iloc[2]))
        self.assertEqual(label.iloc[1], 1.0)

    def test_uncertain_only_masked_and_conflict_flagged(self):
        label, reason, bav, conflict, _ = self.run_rule([("u", "2016-01-01", False, True, False, False, True),
                                                         ("c", "2016-01-01", True, False, False, False, True),
                                                         ("c", "2017-01-01", False, False, True, False, True),
                                                         ("n", "2016-01-01", False, False, True, False, True)])
        self.assertEqual(reason.tolist(), ["uncertain_only", "bav_patient", "bav_patient", "negative"])
        self.assertEqual(conflict.tolist(), [False, True, True, False])
        self.assertEqual(label.iloc[3], 0.0)


class Prosthesis(unittest.TestCase):
    def test_aortic_prosthesis_regex(self):
        self.assertTrue(drl.prosthesis_regex("Prothèse valvulaire aortique mécanique bien assise.", ""))
        self.assertTrue(drl.prosthesis_regex("", "TAVI fonctionnel."))
        self.assertFalse(drl.prosthesis_regex("", "Prothèse valvulaire mitrale mécanique."))
        self.assertFalse(drl.prosthesis_regex("Valve aortique bicuspide.", ""))


class RossSentences(unittest.TestCase):
    def test_a_ross_that_was_done(self):
        for x in ["S/p procédure de Ross, contrôle.", "Statut post-autogreffe pulmonaire en position aortique.",
                  "Homogreffe pulmonaire (procédure de Ross) fonctionnelle.", "Suivi Ross et remplacement de l'aorte.",
                  "Post-op jour 3 Ross-Konno.", "Auto-greffe pulmonaire en position aortique.", "ROSS",
                  "Patient en attente d'un redo Ross.", "Intervention de Ross avec annuloplastie extra-aortique."]:
            self.assertTrue(drl.ross_sentence(x), x)

    def test_planned_discussed_or_not_a_ross(self):
        for x in ["Pré-op Ross.", "Évaluation pré-Ross.", "Sténose aortique sévère en attente de Ross.",
                  "Ross prévu cet automne.", "Remplacement valvulaire vs Ross.", "Procédure de Ross ou RVA.",
                  "Ross?", "Annulation du Ross, évaluation pour TAVI.", "Sa soeur a eu une procédure de Ross.",
                  "Homogreffe pulmonaire pour tétralogie de Fallot.", "Statut post Konno avec prothèse mécanique.",
                  "Valve aortique bicuspide.", "Évaluer avant Ross vs plastie.", "Sténose aortique, pré procédure de Ross.",
                  "Une procédure de Ross pourrait être proposée.", "IRM cardiaque (protocole Ross)."]:
            self.assertFalse(drl.ross_sentence(x), x)


class TransplantSentences(unittest.TestCase):
    def test_a_heart_transplant(self):
        for x in ["Status post greffe cardiaque.", "Greffé cardiaque depuis 3 ans.", "Transplantation cardiaque, suivi.",
                  "Coeur greffé avec bonne fonction.", "Dilatation de l'oreillette gauche associée à une greffe cardiaque.",
                  "Greffé en mars, suivi fonction du greffon.", "S/P greffe, évaluer VG.", "R/O rejet cellulaire.",
                  "Bilan 1 an post greffe.", "Tx cardiaque, contrôle.", "s/p heart transplant.",
                  "En attente d'un redo de greffe cardiaque.", "Greffe cardiaque et rénale combinée."]:
            self.assertTrue(drl.transplant_sentence(x), x)

    def test_not_a_heart_transplant_of_the_patient(self):
        for x in ["Évaluation pré-greffe.", "Insuffisance cardiaque en attente de greffe.", "Bilan pré-greffe / LVAD.",
                  "Candidat à la transplantation cardiaque.", "Pas de greffe envisagée.", "Père greffé cardiaque.",
                  "Greffé rénal, souffle.", "S/P greffe de moelle osseuse.", "Greffe hépatique dans le passé.",
                  "Pas d'anomalie au niveau du greffon aortique.", "Greffon de l'aorte ascendante sans particularité.",
                  "Pontages avec greffe veineuse.", "Statut post autogreffe pulmonaire (procédure de Ross).",
                  "Homogreffe pulmonaire.", "Suivi en clinique de greffe.", "Suivi chimio et greffe.",
                  "Évaluation du donneur potentiel, greffe cardiaque.", "Traitement médical optimal, Tx IC.",
                  "Insuffisance cardiaque avancée, greffe considérée.", "Patient listé pour greffe.",
                  "Post optimisation, évaluation pour assistance ventriculaire ou greffe.", "Bilan greffe / DAV."]:
            self.assertFalse(drl.transplant_sentence(x), x)

    def test_reports_read_every_narrative_field(self):
        rep = pd.DataFrame({drl.IND: ["S/p Ross.", "", "Pré-op Ross."], "Left atrial findings": ["", "Dilatation associée à une greffe cardiaque.", ""],
                            drl.AV: ["", "", ""]})
        ross, transplant = drl.ross_transplant_reports(rep)
        self.assertEqual(ross.tolist(), [True, False, False])
        self.assertEqual(transplant.tolist(), [False, True, False])


class RossTransplantWindows(unittest.TestCase):
    COLS = ["pid", "date", "definite", "uncertain", "contra", "prosth", "has_text", "ross", "transplant"]

    def run_rule(self, rows, on=True):
        d = pd.DataFrame(rows, columns=self.COLS)
        d["date"] = pd.to_datetime(d["date"])
        extra = {"ross": d.ross, "transplant": d.transplant} if on else {}
        return drl.patient_bav_labels(d.pid, d.date, d.definite, d.uncertain, d.contra, d.prosth, d.has_text, **extra)

    def test_off_is_labels_v2(self):
        rows = [("a", "2015-01-01", True, False, False, False, True, False, False),
                ("a", "2016-01-01", False, False, True, False, True, True, False),
                ("a", "2017-01-01", False, False, False, False, True, False, False),
                ("b", "2015-01-01", False, False, False, False, True, False, True)]
        off = self.run_rule(rows, on=False)
        d = pd.DataFrame(rows, columns=self.COLS)
        d["date"] = pd.to_datetime(d["date"])
        v2 = drl.patient_bav_labels(d.pid, d.date, d.definite, d.uncertain, d.contra, d.prosth, d.has_text)
        for a, b in zip(off, v2):
            pd.testing.assert_series_equal(a, b)
        self.assertEqual(off[1].tolist(), ["bav_patient", "bav_patient", "bav_patient", "negative"])

    def test_ross_masks_its_report_and_every_later_one(self):
        label, reason, bav, conflict, replaced = self.run_rule([
            ("a", "2015-01-01", True, False, False, False, True, False, False),   # native bicuspid valve
            ("a", "2018-01-01", False, False, True, False, True, True, False),    # s/p Ross, autograft "tricuspid"
            ("a", "2019-01-01", False, False, True, False, True, False, False),   # later, Ross not restated
            ("b", "2015-01-01", False, False, False, False, True, False, False),
            ("b", "2016-01-01", False, False, False, False, True, False, True)])  # transplant
        self.assertEqual(reason.tolist(), ["bav_patient", "ross", "ross", "negative", "transplant"])
        self.assertEqual(label.iloc[0], 1.0)
        self.assertTrue(label.iloc[1:3].isna().all() and np.isnan(label.iloc[4]))
        self.assertEqual(replaced.tolist(), [False, True, True, False, True])
        self.assertEqual(conflict.tolist(), [False] * 5)   # contra only inside the Ross window: not a conflict

    def test_contra_outside_the_window_still_flags_and_prosthesis_contra_still_counts(self):
        _, reason, _, conflict, _ = self.run_rule([
            ("a", "2014-01-01", False, False, True, False, True, False, False),   # tricuspid before the transplant
            ("a", "2015-01-01", True, False, False, False, True, False, False),
            ("a", "2020-01-01", False, False, True, False, True, False, True),
            ("p", "2015-01-01", True, False, False, False, True, False, False),
            ("p", "2018-01-01", False, False, True, True, True, False, False)])   # prosthesis era: as in labels v2
        self.assertEqual(conflict.tolist(), [True, True, True, True, True])
        self.assertEqual(reason.tolist(), ["bav_patient", "bav_patient", "transplant", "bav_patient", "prosthesis"])

    def test_precedence_prosthesis_then_ross_then_transplant(self):
        _, reason, *_ = self.run_rule([
            ("a", "2015-01-01", False, False, False, True, True, True, True),
            ("a", "2016-01-01", False, False, False, False, True, True, True),
            ("a", "2017-01-01", False, False, False, False, False, False, True)])
        self.assertEqual(reason.tolist(), ["prosthesis", "prosthesis", "prosthesis"])
        _, reason, *_ = self.run_rule([
            ("b", "2015-01-01", False, False, False, False, True, False, False),
            ("b", "2016-01-01", False, False, False, False, True, True, False),
            ("b", "2017-01-01", False, False, False, False, True, False, True),
            ("b", "2018-01-01", False, False, False, False, False, False, False)])
        self.assertEqual(reason.tolist(), ["negative", "ross", "ross", "ross"])
        _, reason, *_ = self.run_rule([("c", "2015-01-01", False, False, False, False, False, False, True)])
        self.assertEqual(reason.tolist(), ["transplant"])   # before no_av_text

    def test_bicuspid_inside_a_window_keeps_the_patient_bav(self):
        label, reason, bav, *_ = self.run_rule([
            ("a", "2015-01-01", False, False, False, False, True, False, False),
            ("a", "2016-01-01", True, False, False, False, True, False, True)])
        self.assertEqual(bav.tolist(), [True, True])
        self.assertEqual(reason.tolist(), ["bav_patient", "transplant"])

    def test_undated_report(self):
        _, reason, *_ = self.run_rule([("a", None, False, False, False, False, True, True, False),
                                       ("a", "2016-01-01", False, False, False, False, True, False, False)])
        self.assertEqual(reason.tolist(), ["ross", "negative"])   # no date: only the report itself


class AssembleRossTransplant(unittest.TestCase):
    """`assemble` end to end on three patients, the option off (labels v2) and on (labels v2.1)."""

    def tables(self):
        rep = pd.DataFrame({
            "Dossier": [1, 1, 1, 2, 2, 3],
            "StudyDate": ["2015-01-01", "2018-01-01", "2019-01-01", "2016-01-01", "2017-01-01", "2016-01-01"],
            drl.IND: ["", "S/p Ross.", "", "", "Status post greffe cardiaque.", "Pré-op Ross."],
            drl.AV: ["Valve aortique bicuspide.", "Valve aortique tricuspide.", "Valve aortique tricuspide.",
                     "Valve aortique bicuspide.", "Valve aortique tricuspide.", "Valve aortique bicuspide."],
            drl.CONCL: [""] * 6, drl.PERI: [""] * 6,
            "bicuspid_category": ["bicuspid", "not_bicuspid", "not_bicuspid", "bicuspid", "not_bicuspid", "bicuspid"],
            "StudyDate_Year": [2015, 2018, 2019, 2016, 2017, 2016]})
        none = pd.DataFrame({"row": pd.Series([], dtype=int), "text_id": pd.Series([], dtype=str)})
        eff = pd.DataFrame({"row": pd.Series([], dtype=int), "shortcut": pd.Series([], dtype=str), "text_id": pd.Series([], dtype=str)})
        return rep, none, eff

    def test_off_and_on(self):
        rep, none, eff = self.tables()
        off, checks_off = drl.assemble(rep, none, {}, none, {}, eff, {})
        on, checks_on = drl.assemble(rep, none, {}, none, {}, eff, {}, mask_ross_transplant=True)
        self.assertEqual(off.labels_v2_version.iloc[0], drl.VERSION)
        self.assertEqual(on.labels_v2_version.iloc[0], drl.VERSION_V2_1)
        self.assertNotIn("av_ross_report", off.columns)
        self.assertEqual(set(checks_off), {"prosthesis_regex_judge_agreement", "judged_av_rows", "effusion_not_judged"})
        self.assertEqual(off.bav_label_reason.tolist(), ["bav_patient"] * 6)
        self.assertEqual(off.bav_patient_conflict.tolist(), [True] * 5 + [False])
        self.assertEqual(on.bav_label_reason.tolist(), ["bav_patient", "ross", "ross", "bav_patient", "transplant", "bav_patient"])
        self.assertEqual(on.bav_patient_conflict.tolist(), [False] * 6)
        self.assertEqual(on.av_ross_report.tolist(), [False, True, False, False, False, False])
        self.assertEqual(on.av_ross_window.tolist(), [False, True, True, False, False, False])
        self.assertEqual(on.heart_transplant_window.tolist(), [False, False, False, False, True, False])
        self.assertEqual(on.av_replaced.tolist(), [False, True, True, False, True, False])
        self.assertEqual(checks_on["ross_reports"], 1)
        self.assertEqual(checks_on["heart_transplant_reports"], 1)
        shared = [c for c in off.columns if c not in ("bav_label", "bav_label_reason", "bav_patient_conflict", "av_replaced",
                                                      "labels_v2_version")]
        pd.testing.assert_frame_equal(off[shared], on[shared])
        out, _ = drl.summary(on)
        self.assertEqual(out["av_ross_window"], {"reports": 2, "patients": 1})

    def test_summary_dir_keeps_the_work_dir_untouched(self):
        rep, none, eff = self.tables()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "work").mkdir(); (d / "judge").mkdir(); (d / "summary").mkdir()
            rep.to_parquet(d / "reports.parquet")
            none.to_parquet(d / "judge" / "inputs.parquet"); none.to_parquet(d / "work" / "morph_inputs.parquet")
            eff.to_parquet(d / "work" / "effusion_inputs.parquet")
            before = sorted(p.name for p in (d / "work").iterdir())
            drl.main(["assemble", "--bicuspid-reports", str(d / "reports.parquet"), "--bicuspid-judge-dir", str(d / "judge"),
                      "--work-dir", str(d / "work"), "--out", str(d / "out.parquet"), "--mask-ross-transplant",
                      "--summary-dir", str(d / "summary")])
            self.assertEqual(sorted(p.name for p in (d / "work").iterdir()), before)
            self.assertEqual(sorted(p.name for p in (d / "summary").iterdir()), ["labels_v2_counts_by_year.csv", "labels_v2_summary.json"])
            out = pd.read_parquet(d / "out.parquet")
            self.assertEqual(out.bav_label_reason.tolist()[1], "ross")


if __name__ == "__main__":
    unittest.main()
