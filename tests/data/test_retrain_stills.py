"""data/retrain_stills.py and src/datasets/utils/stills_check.py on a synthetic still table: which stills are kept,
the vendor allow-list, flagged-still removal, split / exclusion / monitor / year / video-study filters, the hard
re-check that refuses an excluded vendor or patient, the `snippet` keys and the trainer's `data.stills` checks."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import yaml

import retrain_stills as rs
from src.datasets.utils import stills_check as sc
from src.datasets.utils.exclusion_check import sha256_file

PNG = ".png"
MP4 = ".mp4"  # built, not literal
VENDOR_A, VENDOR_B, VENDOR_C = "Vendor A", "Vendor B", "Vendor C"     # passed
VENDOR_SMALL, VENDOR_FAILED, VENDOR_FAILED_2 = "Vendor D", "Vendor E", "Vendor F"
# A synthetic vendor policy: the real per-vendor results are private, outside the repository.
VENDOR_POLICY = {"passed": [VENDOR_A, VENDOR_B, VENDOR_C], "small_sample": [VENDOR_SMALL],
                 "failed": [VENDOR_FAILED, VENDOR_FAILED_2, ""]}
PASSED = sorted(VENDOR_POLICY["passed"])

# still_id, year, patient folder, study folder, manufacturer, why it is dropped ("" = kept)
STILLS = [
    ("s01", "2022", "101", "st1", VENDOR_A, ""),
    ("s02", "2022", "101", "st1", VENDOR_FAILED, "vendor"),
    ("s03", "2022", "101", "st1", VENDOR_A, "flagged"),          # in OCR folder A's flagged_ids.csv
    ("s04", "2022", "101", "st1", VENDOR_A, "flagged"),          # not clean in OCR folder B's ocr table only
    ("s05", "2022", "101", "st1", VENDOR_B, ""),
    ("s06", "2022", "101", "st1", VENDOR_SMALL, "vendor"),      # small-sample vendor: excluded by default
    ("s07", "2022", "101", "st1", "", "vendor"),           # unknown manufacturer
    ("s08", "2022", "101", "st1b", VENDOR_A, "no_video_study"),  # a study without clips in the video manifest
    ("s09", "2021", "102", "st2", VENDOR_A, "not_train"),        # validation patient
    ("s10", "2020", "103", "st3", VENDOR_A, "excluded_patient"),  # on the exclusion list
    ("s11", "2020", "104", "st4", VENDOR_A, "excluded_patient"),  # its study belongs to an excluded patient (map)
    ("s12", "2019", "105", "st5", VENDOR_A, "drop_patients:monitor"),
    ("s13", "2024", "106", "st6", VENDOR_A, ""),
    ("s14", "2025", "107", "st7", VENDOR_A, "year"),
    ("s15", "2023", "108", "st8", VENDOR_A, "not_train"),        # not in the archive split at all
]


def write_png(path):
    import cv2

    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.full((6, 8, 3), 90, np.uint8))


class Fixture:
    """A private folder with a still table, patient splits, a frozen exclusion folder, monitor patients, two OCR
    check folders, a video manifest and the synthetic vendor policy (named by `$ECHOJEPA_STILLS_VENDOR_POLICY`
    until `close`)."""

    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="retrain_stills_")
        self.vendor_policy = self.path("vendor_policy.json")
        with open(self.vendor_policy, "w") as f:
            json.dump(VENDOR_POLICY, f)
        self._env = mock.patch.dict(os.environ, {sc.VENDOR_POLICY_ENV: self.vendor_policy})
        self._env.start()
        self.media = os.path.join(self.root, "MP4")
        rows = []
        for sid, year, patient, study, vendor, _ in STILLS:
            path = os.path.join(self.media, year, patient, study, f"{sid}{PNG}")
            write_png(path)
            rows.append({"still_id": sid, "png_path": path, "manufacturer": vendor, "year": year,
                         "split": "train", "study_id": study, "still_type": "cw_AV", "mode": "CW"})
        bad = os.path.join(self.media, "2022", f"odd{PNG}")  # wrong layout
        write_png(bad)
        rows.append({"still_id": "s16", "png_path": bad, "manufacturer": VENDOR_A, "year": "2022", "split": "train",
                     "study_id": "x", "still_type": "", "mode": "CW"})
        self.stills = self.path("stills.csv")
        pd.DataFrame(rows).to_csv(self.stills, index=False)

        self.splits = self.path("patient_splits.csv")
        pd.DataFrame({"patient_id": ["101", "102", "103", "104", "105", "106", "107", "109"],
                      "split": ["train", "val", "train", "train", "train", "train", "train", "test"]}
                     ).to_csv(self.splits, index=False)

        ex = os.path.join(self.root, "exclusion", "v1")
        os.makedirs(ex)
        self.exclusion = os.path.join(ex, "exclusion_patients.csv")
        pd.DataFrame({"patient_id": ["103", "109", "107"], "sources": "test"}).to_csv(self.exclusion, index=False)
        study_map = os.path.join(ex, "study_patient_map.csv")
        pd.DataFrame({"study_id": ["st3", "st4"], "patient_id": ["103", "109"]}).to_csv(study_map, index=False)
        with open(os.path.join(ex, "MANIFEST.json"), "w") as f:
            json.dump({"version": "v1", "outputs": {
                "exclusion_patients.csv": {"sha256": sha256_file(self.exclusion)},
                "study_patient_map.csv": {"sha256": sha256_file(study_map)}}}, f)

        self.monitor = self.path("monitor_patients.csv")
        pd.DataFrame({"patient_id": ["105"]}).to_csv(self.monitor, index=False)

        self.ocr_a = os.path.join(self.root, "ocr_a")
        os.makedirs(self.ocr_a)
        pd.DataFrame({"still_id": ["s03"]}).to_csv(os.path.join(self.ocr_a, "flagged_ids.csv"), index=False)
        pd.DataFrame({"key": ["s01", "s03"], "status": ["clean", "identifier"]}).to_parquet(
            os.path.join(self.ocr_a, "ocr_dev.parquet"))
        self.ocr_b = os.path.join(self.root, "ocr_b")
        os.makedirs(self.ocr_b)
        pd.DataFrame({"still_id": ["s03"]}).to_csv(os.path.join(self.ocr_b, "flagged_ids.csv"), index=False)
        pd.DataFrame({"key": ["s04", "s05"], "status": ["possible", "clean"]}).to_parquet(
            os.path.join(self.ocr_b, "ocr_test.parquet"))

        self.video = self.path("train.csv")
        with open(self.video, "w") as f:
            for year, patient, study in (("2022", "101", "st1"), ("2021", "102", "st2"), ("2020", "103", "st3"),
                                         ("2020", "104", "st4"), ("2019", "105", "st5"), ("2024", "106", "st6"),
                                         ("2025", "107", "st7"), ("2023", "108", "st8")):
                f.write(f"{os.path.join(self.media, year, patient, study, 'clip' + MP4)} 0\n")

    def path(self, name):
        return os.path.join(self.root, name)

    def build_args(self, out="stills_v1", *extra):
        return ["build", "--stills", self.stills, "--patient-splits", self.splits, "--exclusion", self.exclusion,
                "--drop-patients", f"monitor={self.monitor}", "--video-manifest", self.video,
                "--flagged", self.ocr_a, "--flagged", self.ocr_b, "--out", self.path(out), *extra]

    def close(self):
        self._env.stop()
        shutil.rmtree(self.root, ignore_errors=True)


class TestBuild(unittest.TestCase):

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def test_keeps_only_safe_stills_with_one_reason_each(self):
        info = rs.main(self.fx.build_args())
        out = self.fx.path("stills_v1")
        kept = pd.read_parquet(os.path.join(out, sc.KEPT_TABLE))
        self.assertEqual(sorted(kept.still_id), ["s01", "s05", "s13"])
        self.assertEqual(set(kept.manufacturer), {VENDOR_A, VENDOR_B})
        self.assertEqual(set(kept.archive_split), {"train"})
        decisions = pd.read_parquet(os.path.join(out, "stills_decisions.parquet")).set_index("still_id")
        for sid, *_, why in STILLS:
            with self.subTest(still=sid):
                self.assertEqual(decisions.loc[sid, "drop_reason"], why)
        self.assertEqual(decisions.loc["s16", "drop_reason"], "path_layout")
        with open(os.path.join(out, sc.STILLS_CSV)) as f:
            rows = f.read().splitlines()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r.endswith(f"{PNG} 0") for r in rows))
        self.assertEqual(info["final"]["stills"], 3)
        self.assertEqual(info["flagged"]["union"], 2)            # s03 (list) + s04 (ocr table only)
        self.assertEqual(info["vendors"]["allowed"], PASSED)
        self.assertIn(VENDOR_FAILED, info["vendors"]["excluded_in_table"])
        self.assertEqual(oct(os.stat(out).st_mode & 0o777), "0o700")
        with open(os.path.join(out, sc.MANIFEST_FILE)) as f:
            manifest = json.load(f)
        self.assertEqual(manifest["outputs"][sc.STILLS_CSV]["sha256"], sha256_file(os.path.join(out, sc.STILLS_CSV)))
        self.assertEqual(manifest["rules"]["max_year"], 2024)
        self.assertEqual(manifest["vendors"]["policy_sha256"], sha256_file(self.fx.vendor_policy))

    def test_without_a_vendor_policy_nothing_is_built(self):
        with mock.patch.dict(os.environ):
            del os.environ[sc.VENDOR_POLICY_ENV]
            with self.assertRaisesRegex(SystemExit, "No vendor policy"):
                rs.main(self.fx.build_args("no_policy"))
        with mock.patch.dict(os.environ, {sc.VENDOR_POLICY_ENV: self.fx.path("no_such_policy.json")}):
            with self.assertRaisesRegex(SystemExit, "names no readable file"):
                rs.main(self.fx.build_args("no_policy"))
        self.assertFalse(os.path.exists(self.fx.path("no_policy")))

    def test_a_malformed_vendor_policy_is_refused(self):
        bad = {
            "exactly the keys": {"passed": [VENDOR_A], "failed": []},
            "no passed vendor": {**VENDOR_POLICY, "passed": []},
            "two lists": {**VENDOR_POLICY, "small_sample": [VENDOR_A]},
            "empty manufacturer": {**VENDOR_POLICY, "passed": [VENDOR_A, " "]},
            "twice": {**VENDOR_POLICY, "failed": [VENDOR_FAILED, VENDOR_FAILED]},
        }
        for message, policy in bad.items():
            path = self.fx.path("bad_policy.json")
            with open(path, "w") as f:
                json.dump(policy, f)
            with self.subTest(case=message), self.assertRaisesRegex(sc.StillsCheckError, message):
                sc.load_vendor_policy(path)

    def test_small_sample_vendors_only_when_asked(self):
        rs.main(self.fx.build_args("with_small", "--include-small-sample-vendors"))
        kept = pd.read_parquet(os.path.join(self.fx.path("with_small"), sc.KEPT_TABLE))
        self.assertIn("s06", set(kept.still_id))

    def test_failed_or_unknown_vendors_cannot_be_allowed(self):
        for vendors in ([VENDOR_FAILED], [VENDOR_A, VENDOR_FAILED_2], ["Some New Scanner"], [""]):
            with self.subTest(vendors=vendors), self.assertRaises(SystemExit):
                rs.main(self.fx.build_args("v", "--vendors", *vendors))
        self.assertFalse(os.path.exists(self.fx.path("v")))

    def test_flagged_ids_of_another_table_are_refused(self):
        pd.DataFrame({"still_id": ["not_a_still"]}).to_csv(os.path.join(self.fx.ocr_b, "flagged_ids.csv"), index=False)
        with self.assertRaisesRegex(SystemExit, "not stills"):
            rs.main(self.fx.build_args())

    def test_needs_flagged_folders_train_split_and_no_2025(self):
        args = [a for a in self.fx.build_args() if a not in ("--flagged", self.fx.ocr_a, self.fx.ocr_b)]
        with self.assertRaisesRegex(SystemExit, "flagged"):
            rs.main(args)
        with self.assertRaisesRegex(SystemExit, "held out"):
            rs.main(self.fx.build_args("y", "--max-year", "2025"))
        with self.assertRaisesRegex(SystemExit, "train split only"):
            rs.main(self.fx.build_args("s", "--splits", "train", "val"))

    def test_never_overwrites_and_never_writes_in_the_repository(self):
        rs.main(self.fx.build_args())
        with self.assertRaisesRegex(SystemExit, "exists"):
            rs.main(self.fx.build_args())
        args = self.fx.build_args()
        args[args.index("--out") + 1] = os.path.join(rs.REPO_ROOT, "stills_out_test")
        with self.assertRaises(SystemExit):
            rs.main(args)
        self.assertFalse(os.path.exists(os.path.join(rs.REPO_ROOT, "stills_out_test")))

    def test_missing_files_stop_the_build(self):
        os.remove(os.path.join(self.fx.media, "2022", "101", "st1", f"s01{PNG}"))
        with self.assertRaisesRegex(SystemExit, "do not exist"):
            rs.main(self.fx.build_args())
        self.assertEqual([n for n in os.listdir(self.fx.root) if n.startswith("stills_v1")], [])


class TestVerify(unittest.TestCase):
    """The hard re-check the builder and the trainer run."""

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        rs.main(self.fx.build_args())
        self.dir = self.fx.path("stills_v1")
        self.csv = os.path.join(self.dir, sc.STILLS_CSV)

    def tamper(self, still_id, **changes):
        """Add a still to the kept table and stills.csv, and record the new checksums, as a builder bug would."""
        kept = pd.read_parquet(os.path.join(self.dir, sc.KEPT_TABLE))
        row = kept.iloc[0].copy()
        row["still_id"] = still_id
        row["png_path"] = row["png_path"].replace(f"s01{PNG}", f"{still_id}{PNG}")
        for k, v in changes.items():
            row[k] = v
        kept = pd.concat([kept, row.to_frame().T], ignore_index=True)
        kept.to_parquet(os.path.join(self.dir, sc.KEPT_TABLE), index=False)
        with open(self.csv, "a") as f:
            f.write(f"{row['png_path']} 0\n")
        path = os.path.join(self.dir, sc.MANIFEST_FILE)
        with open(path) as f:
            manifest = json.load(f)
        for name in (sc.STILLS_CSV, sc.KEPT_TABLE):
            manifest["outputs"][name]["sha256"] = sha256_file(os.path.join(self.dir, name))
        with open(path, "w") as f:
            json.dump(manifest, f)

    def test_a_clean_folder_passes(self):
        record = sc.verify_stills_dir(self.csv, vendors=PASSED, exclusion_csv=self.fx.exclusion)
        self.assertEqual(record["stills"], 3)
        self.assertEqual(record["by_vendor"], {VENDOR_A: 2, VENDOR_B: 1})

    def test_an_edited_file_is_refused(self):
        with open(self.csv, "a") as f:
            f.write(f"/x/2022/1/2/z{PNG} 0\n")
        with self.assertRaisesRegex(sc.StillsCheckError, "changed after it was built"):
            sc.verify_stills_dir(self.csv)

    def test_an_excluded_vendor_is_refused(self):
        for vendor in (VENDOR_FAILED, "", VENDOR_SMALL):
            with self.subTest(vendor=vendor):
                fx = Fixture()
                self.addCleanup(fx.close)
                rs.main(fx.build_args())
                self.fx, self.dir = fx, fx.path("stills_v1")
                self.csv = os.path.join(self.dir, sc.STILLS_CSV)
                self.tamper("s99", manufacturer=vendor)
                with self.assertRaisesRegex(sc.StillsCheckError, "outside the allow-list"):
                    sc.verify_stills_dir(self.csv)

    def test_excluded_monitor_flagged_val_and_2025_stills_are_refused(self):
        cases = {"excluded patients": dict(patient_id="103"), "drop list monitor": dict(patient_id="105"),
                 "flagged": dict(still_id="s03"), "not in the archive train split": dict(archive_split="val"),
                 "after 2024": dict(year="2025")}
        for message, change in cases.items():
            with self.subTest(case=message):
                fx = Fixture()
                self.addCleanup(fx.close)
                rs.main(fx.build_args())
                self.fx, self.dir = fx, fx.path("stills_v1")
                self.csv = os.path.join(self.dir, sc.STILLS_CSV)
                self.tamper(change.pop("still_id", "s98"), **change)
                with self.assertRaisesRegex(sc.StillsCheckError, message):
                    sc.verify_stills_dir(self.csv, exclusion_csv=fx.exclusion)

    def test_another_exclusion_list_or_vendor_list_is_refused(self):
        other = self.fx.path("other_exclusion.csv")
        pd.DataFrame({"patient_id": ["999"]}).to_csv(other, index=False)
        with self.assertRaisesRegex(sc.StillsCheckError, "not the one the stills manifest was built with"):
            sc.verify_stills_dir(self.csv, exclusion_csv=other)
        with self.assertRaisesRegex(sc.StillsCheckError, "differs from the vendors"):
            sc.verify_stills_dir(self.csv, vendors=[VENDOR_A])

    def test_cli_verify(self):
        record = rs.main(["verify", "--manifest", self.csv, "--exclusion", self.fx.exclusion])
        self.assertEqual(record["stills"], 3)


class TestSnippetAndTrainerChecks(unittest.TestCase):

    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        rs.main(self.fx.build_args())
        self.csv = os.path.join(self.fx.path("stills_v1"), sc.STILLS_CSV)

    def data_section(self, **overrides):
        out = self.fx.path("snippet.yaml")
        if os.path.exists(out):
            os.remove(out)
        rs.main(["snippet", "--stills-manifest", self.csv, "--share", "0.1", "--video-manifest", self.fx.video,
                 "--frames", "16", "--out", out])
        with open(out) as f:
            data = yaml.safe_load(f)
        data.update(overrides)
        return data

    def test_snippet_gives_the_share_to_the_stills(self):
        data = self.data_section()
        self.assertEqual(data["datasets"], [self.fx.video, self.csv])
        self.assertAlmostEqual(data["datasets_weights"][1] / sum(data["datasets_weights"]), 0.1)
        self.assertEqual(data["dataset_fpcs"], [16, 16])
        self.assertEqual(data["stills"]["vendors"], PASSED)
        self.assertEqual(sc.check_stills_config(data)["index"], 1)

    def test_view_family_snippet_keeps_family_proportions(self):
        fam = self.fx.path("datasets_snippet_16f.yaml")
        with open(fam, "w") as f:
            yaml.safe_dump({"datasets": ["/m/train_a.csv", "/m/train_b.csv"], "datasets_weights": [0.75, 0.25],
                            "dataset_fpcs": [16, 16]}, f)
        out = self.fx.path("mixed.yaml")
        data = rs.main(["snippet", "--stills-manifest", self.csv, "--share", "0.1", "--video-snippet", fam,
                        "--out", out])
        w = data["datasets_weights"]
        self.assertEqual(len(data["datasets"]), 3)
        self.assertAlmostEqual(w[0] / w[1], 3.0)
        self.assertAlmostEqual(w[2] / sum(w), 0.1)
        self.assertEqual(data["dataset_fpcs"], [16, 16, 16])

    def test_config_problems_are_refused(self):
        bad = {
            "share": self.data_section(datasets_weights=[0.8, 0.2]),
            "exactly once": self.data_section(datasets=[self.fx.video, self.fx.video]),
            "longest clip": self.data_section(dataset_fpcs=[32, 16]),
            "needs datasets_weights": self.data_section(datasets_weights=None),
        }
        placeholder = self.data_section()
        placeholder["stills"] = {**placeholder["stills"], "manifest": "/your_stills/stills.csv"}
        bad["placeholder"] = placeholder
        unsafe = self.data_section()
        unsafe["stills"] = {**unsafe["stills"], "vendors": [VENDOR_A, VENDOR_FAILED]}
        bad["never allowed"] = unsafe
        unfilled = self.data_section()
        unfilled["stills"] = {**unfilled["stills"], "vendors": ["your_passed_vendors"]}
        bad["vendors is still a placeholder"] = unfilled
        for message, data in bad.items():
            with self.subTest(case=message), self.assertRaisesRegex(sc.StillsCheckError, message):
                sc.check_stills_config(data)

    def test_training_check_passes_and_records(self):
        record = sc.check_training_stills(self.data_section(), self.fx.exclusion)
        self.assertEqual((record["stills"], record["share"], record["datasets_index"]), (3, 0.1, 1))
        with self.assertRaisesRegex(sc.StillsCheckError, "exclusion_list"):
            sc.check_training_stills(self.data_section(), None)

    def test_image_rows_outside_data_stills_are_refused(self):
        data = self.data_section()
        data.pop("stills")
        with self.assertRaisesRegex(sc.StillsCheckError, "image rows"):
            sc.check_training_stills(data, self.fx.exclusion)
        video_only = {"datasets": [self.fx.video], "dataset_fpcs": [16]}
        self.assertIsNone(sc.check_training_stills(video_only, self.fx.exclusion))
        mixed = self.fx.path("mixed_stills.csv")
        shutil.copy(self.csv, mixed)
        with open(mixed, "a") as f:
            f.write(f"/x/2022/1/2/clip{MP4} 0\n")
        data = self.data_section()
        data["datasets"][1] = mixed
        data["stills"] = {**data["stills"], "manifest": mixed}
        with self.assertRaisesRegex(sc.StillsCheckError, "not images"):
            sc.check_training_stills(data, self.fx.exclusion)

    def test_run_record_entry(self):
        entry = sc.run_record_entry(self.data_section()["stills"])
        self.assertEqual(entry["share"], 0.1)
        self.assertEqual(entry["stills"], 3)
        self.assertEqual(entry["vendors_built"], PASSED)
        self.assertEqual(entry["stills_csv_sha256"], sha256_file(self.csv))
        self.assertIsNone(sc.run_record_entry(None))
        self.assertEqual(sc.run_record_entry({"manifest": "/nowhere/stills.csv"})["error"], "FileNotFoundError")


if __name__ == "__main__":
    unittest.main()
