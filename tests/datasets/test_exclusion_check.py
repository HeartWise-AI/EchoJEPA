# tests/datasets/test_exclusion_check.py

"""Tests for the load-time exclusion check. Synthetic identifiers and paths only."""

import json
import os
import tempfile
import unittest

import pandas as pd

from src.datasets.utils.exclusion_check import (
    ExcludedPatientsError,
    assert_no_excluded_patients,
    normalize_patient,
    normalize_study,
    sha256_file,
)

ROOT = "/data/MP4"


def video(year, patient, study, n):
    return f"{ROOT}/{year}/{patient}/{study}/{n:04d}.mp4"


class ExclusionCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "v1")
        os.makedirs(self.dir)
        self.listed = os.path.join(self.dir, "exclusion_patients.csv")
        pd.DataFrame({"patient_id": ["102", "103"], "sources": ["archive:val", "archive:test"]}).to_csv(
            self.listed, index=False)
        self.map = os.path.join(self.dir, "study_patient_map.csv")
        pd.DataFrame({"study_id": ["1.1", "1.2", "1.3", "1.4"], "patient_id": ["101", "102", "103", "104"]}).to_csv(
            self.map, index=False)
        self.write_manifest_json()

    def tearDown(self):
        self.tmp.cleanup()

    def write_manifest_json(self):
        with open(os.path.join(self.dir, "MANIFEST.json"), "w") as f:
            json.dump({"version": "v1", "outputs": {"exclusion_patients.csv": {"sha256": sha256_file(self.listed)}}}, f)

    def manifest(self, rows, name="train.csv", sep=" "):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.writelines(f"{r}{sep}0\n" for r in rows)
        return path

    def test_clean_manifest_passes_and_records_provenance(self):
        rows = [video(2010, 101, "1.1", i) for i in range(5)] + [video(2012, "0104", "1.4", 1)]
        record = assert_no_excluded_patients(self.manifest(rows), self.listed)
        self.assertEqual(record["rows"], 6)
        self.assertEqual(record["patients"], 2)
        self.assertEqual(record["excluded_rows"], 0)
        self.assertEqual(record["exclusion_sha256"], sha256_file(self.listed))
        self.assertEqual(record["exclusion_version"], "v1")
        self.assertTrue(record["study_map"].endswith("study_patient_map.csv"))  # found beside the list

    def test_excluded_patient_fails_with_counts_only(self):
        rows = [video(2010, 101, "1.1", 1), video(2011, 102, "1.2", 1), video(2011, 102, "1.2", 2),
                video(2013, "'0103'", "1.3", 1)]
        with self.assertRaises(ExcludedPatientsError) as ctx:
            assert_no_excluded_patients(self.manifest(rows), self.listed)
        message = str(ctx.exception)
        self.assertIn("3 rows (2 studies, 2 patients)", message)
        for identifier in ("102", "103", "1.2", "1.3"):
            self.assertNotIn(f"/{identifier}/", message)
            self.assertNotIn(f" {identifier} ", message)

    def test_study_map_catches_a_path_without_the_patient(self):
        # Layout <root>/<year>/<study>/<file>: the "patient" folder is a year; the map gives the patient.
        rows = [f"{ROOT}/2011/1.2/0001.mp4"]
        with self.assertRaises(ExcludedPatientsError) as ctx:
            assert_no_excluded_patients(self.manifest(rows), self.listed, patient_depth=4)
        self.assertIn("path layout", str(ctx.exception))
        with self.assertRaises(ExcludedPatientsError) as ctx:
            assert_no_excluded_patients(self.manifest(rows), self.listed, patient_depth=4,
                                        allow_layout_mismatch=True)
        self.assertIn("belong to excluded patients", str(ctx.exception))

    def test_unresolved_rows_fail_unless_allowed(self):
        rows = ["0001.mp4", video(2010, 101, "1.1", 1)]
        with self.assertRaises(ExcludedPatientsError) as ctx:
            assert_no_excluded_patients(self.manifest(rows), self.listed, study_map=False)
        self.assertIn("1 rows cannot be mapped", str(ctx.exception))
        record = assert_no_excluded_patients(self.manifest(rows), self.listed, study_map=False, max_unresolved=1)
        self.assertEqual(record["unresolved_rows"], 1)
        # No patient folder in the path, but the study folder is in the map: resolved (and here excluded).
        with self.assertRaises(ExcludedPatientsError) as ctx:
            assert_no_excluded_patients(self.manifest(["1.2/0001.mp4", "1.1/0001.mp4"]), self.listed)
        self.assertIn("1 rows (1 studies, 1 patients)", str(ctx.exception))
        self.assertNotIn("cannot be mapped", str(ctx.exception))

    def test_changed_list_is_refused(self):
        with open(self.listed, "a") as f:
            f.write("999,extra\n")
        with self.assertRaises(ExcludedPatientsError) as ctx:
            assert_no_excluded_patients(self.manifest([video(2010, 101, "1.1", 1)]), self.listed)
        self.assertIn("changed after it was frozen", str(ctx.exception))
        self.write_manifest_json()
        with self.assertRaises(ExcludedPatientsError):
            assert_no_excluded_patients(self.manifest([video(2010, 101, "1.1", 1)]), self.listed,
                                        expected_sha256="0" * 64)

    def test_several_manifests_and_double_colon_separator(self):
        a = self.manifest([video(2010, 101, "1.1", 1)], "a.csv")
        b = self.manifest([video(2011, 102, "1.2", 1)], "b.csv", sep="::")
        self.assertEqual(assert_no_excluded_patients([a], self.listed)["rows"], 1)
        with self.assertRaises(ExcludedPatientsError):
            assert_no_excluded_patients([a, b], self.listed)

    def test_normalisation(self):
        got = list(normalize_patient(["'00123'", " 123 ", "123.0", '"45"', "", "0000", "NA", "inconnu", None]))
        self.assertEqual(got[:4], ["123", "123", "123", "45"])
        self.assertTrue(all(pd.isna(x) for x in got[4:]))
        self.assertEqual(list(normalize_study(["'1.2.3'", " 1.2.3", "NULL"]))[:2], ["1.2.3", "1.2.3"])
        self.assertTrue(pd.isna(normalize_study(["NULL"])[0]))

    def test_many_rows(self):
        rows = [video(2000 + (i % 20), 1000 + i // 40, f"2.{i // 40}", i % 40) for i in range(200_000)]
        record = assert_no_excluded_patients(self.manifest(rows), self.listed, study_map=False)
        self.assertEqual(record["rows"], 200_000)
        self.assertEqual(record["patients"], 5000)


if __name__ == "__main__":
    unittest.main()
