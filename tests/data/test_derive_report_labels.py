# tests/data/test_derive_report_labels.py

"""`data/derive_report_labels.py`: effusion routing, judge majority, the 3 effusion classes and the per-patient BAV
rule, on hand-made rows (no API call)."""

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


if __name__ == "__main__":
    unittest.main()
