# tests/data/test_build_pretrain_monitor.py

"""build_pretrain_monitor.py on a synthetic cohort: train patients only, the exclusion list, one EF clip plus one
other view per patient, the existence check, the probe split by patient, determinism, and the monitor's own file
checks. Identifiers and paths are made up."""

import json
import os
import tempfile
import unittest

import pandas as pd

import build_pretrain_monitor as bpm
from app.vjepa_2_1.monitor import MonitorLabels, read_clip_paths
from build_manifests import REPO_ROOT

N_TRAIN = 40  # train patients 100..139 (100 excluded, 101 archive-val, 102 no EF, 103 only OTHER besides EF)


class Fixture:
    def __init__(self, root):
        self.root = root
        rows, studies, splits = [], [], []

        def add(pid, view, n, split="train", year=2020, exists=True):
            path = os.path.join(root, "mp4", str(year), pid, f"s{pid}", f"{n}.mp4")
            if exists:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(b"x")
            rows.append({"patient_id": pid, "study_id": f"s{pid}", "split": split, "view": view, "video_path": path,
                         "acq_category": "bmode"})
            return path

        for i in range(N_TRAIN):
            pid = f"{100 + i}"
            add(pid, "A4C", 0)
            add(pid, "A2C", 1)
            add(pid, "OTHER", 2)
            if i != 3:
                add(pid, "PLAX", 3)
                add(pid, "PSAX", 4)
            studies.append({"study_id": f"s{pid}", "lvef": "" if i == 2 else str(30 + i)})
            splits.append({"patient_id": pid, "split": "val" if i == 1 else "train"})
        self.missing = add("105", "A4C", 5, exists=False)  # in the table, not on disk
        add("900", "A4C", 0, split="val")
        studies.append({"study_id": "s900", "lvef": "50"})
        splits.append({"patient_id": "900", "split": "val"})
        self.late = add("106", "PLAX", 9, year=2025)
        self.paths = {}
        self.write("videos", pd.DataFrame(rows))
        self.write("targets", pd.DataFrame(studies))
        self.write("splits", pd.DataFrame(splits))
        self.write("exclusion", pd.DataFrame({"patient_id": ["'0100'", "900"]}))

    def write(self, name, df):
        path = os.path.join(self.root, f"{name}.csv")
        df.to_csv(path, index=False)
        self.paths[name] = path

    def args(self, out, *extra):
        return bpm.parse_args(["--videos", self.paths["videos"], "--targets", self.paths["targets"],
                               "--patient-splits", self.paths["splits"], "--exclusion", self.paths["exclusion"],
                               "--study-map", "", "--out", os.path.join(self.root, out), *extra])


class BuildMonitorTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fx = Fixture(self.tmp.name)

    def build(self, out="out", *extra):
        info = bpm.build(self.fx.args(out, *extra))
        folder = os.path.join(self.tmp.name, out)
        clips = read_clip_paths(os.path.join(folder, bpm.CLIPS_FILE))
        labels = pd.read_csv(os.path.join(folder, bpm.LABELS_FILE), dtype=str, keep_default_na=False)
        return info, folder, clips, labels

    def test_selection_rules(self):
        info, folder, clips, labels = self.build("out", "--clips", "60")
        self.assertEqual(len(clips), 60)
        self.assertEqual(labels.path.tolist(), clips)
        patients = set(labels.patient_id)
        self.assertEqual(len(patients), 30)  # 2 clips each
        self.assertFalse(patients & {"100", "900"})    # excluded
        self.assertNotIn("101", patients)              # not train in the archive split
        self.assertNotIn("102", patients)              # no EF target
        self.assertNotIn("OTHER", set(labels.view))
        for pid, g in labels.groupby("patient_id"):
            self.assertEqual(len(g), 2)
            ef_views = g[g.ef != ""]
            self.assertGreaterEqual(len(ef_views), 1)
            self.assertTrue(set(ef_views.view) <= {"A4C", "A2C"})
            self.assertEqual(float(ef_views.ef.iloc[0]), int(pid) - 70)
            other = g[g.ef == ""]
            if pid == "103":   # no other view besides OTHER: the second EF view
                self.assertEqual(sorted(g.view), ["A2C", "A4C"])
            else:
                self.assertEqual(len(other), 1)
                self.assertIn(other.view.iloc[0], {"PLAX", "PSAX"})
        # The probe split is by patient, half and half.
        per_patient = labels.groupby("patient_id").split.nunique()
        self.assertTrue((per_patient == 1).all())
        self.assertEqual(labels.drop_duplicates("patient_id").split.value_counts().to_dict(), {"fit": 15, "score": 15})
        with open(os.path.join(folder, bpm.PATIENTS_FILE)) as f:
            self.assertEqual(sorted(f.read().split()[1:]), sorted(patients))
        manifest = json.load(open(os.path.join(folder, bpm.MANIFEST_FILE)))
        self.assertEqual(manifest["monitor_check"]["overlap_excluded_rows"], 0)
        self.assertEqual(manifest["counts"]["clips"], 60)
        self.assertEqual(manifest["inputs"]["exclusion"]["sha256"], bpm.sha256(self.fx.paths["exclusion"]))
        self.assertEqual(manifest["outputs"][bpm.CLIPS_FILE]["sha256"],
                         bpm.sha256(os.path.join(folder, bpm.CLIPS_FILE)))
        # The monitor reads the files as the trainer will.
        MonitorLabels(os.path.join(folder, bpm.LABELS_FILE), clips)

    def test_missing_files_are_skipped_and_late_years_dropped(self):
        info, _, clips, _ = self.build("out", "--clips", "1000", "--max-year", "2024")
        self.assertNotIn(self.fx.missing, clips)
        self.assertNotIn(self.fx.late, clips)
        self.assertEqual(len(clips), 2 * (N_TRAIN - 3))  # every usable patient, 2 clips each
        rules = {w["rule"]: w["removed_clips"] for w in info["waterfall"]}
        self.assertEqual(rules["after_max_year"], 1)
        self.assertEqual(rules["archive_not_train"], 5)

    def test_deterministic_and_seeded(self):
        _, _, a, la = self.build("a", "--clips", "40")
        _, _, b, lb = self.build("b", "--clips", "40")
        _, _, c, _ = self.build("c", "--clips", "40", "--seed", "1")
        self.assertEqual(a, b)
        self.assertTrue(la.equals(lb))
        self.assertNotEqual(a, c)

    def test_new_view_labels_replace_the_table(self):
        videos = pd.read_csv(self.fx.paths["videos"])
        relabel = videos[["video_path"]].assign(view="OTHER")
        relabel.loc[videos.view.isin(["A4C", "PLAX"]), "view"] = videos.view
        self.fx.write("views", relabel)
        _, _, _, labels = self.build("out", "--views", self.fx.paths["views"], "--clips", "1000")
        self.assertEqual(set(labels.view), {"A4C", "PLAX"})

    def test_view_labels_merged_to_their_parent_classes(self):
        # s5-style labels (finer classes) become the 20 parent classes the monitor's view probe then scores.
        videos = pd.read_csv(self.fx.paths["videos"])
        fine = {"A4C": "A4C", "A2C": "A2C", "PLAX": "PLAX_ZOOM_AV", "PSAX": "PSAX_MID", "OTHER": "OTHER"}
        self.fx.write("views", videos[["video_path"]].assign(view=videos.view.map(fine)))
        info, _, _, labels = self.build("out", "--views", self.fx.paths["views"], "--view-parents")
        self.assertTrue(set(labels.view) <= {"A4C", "A2C", "PLAX_ZOOM", "PSAX"})
        self.assertIn("PSAX", set(labels.view))
        self.assertTrue(info["parameters"]["view_parents"])
        _, _, _, unmerged = self.build("raw", "--views", self.fx.paths["views"])
        self.assertIn("PSAX_MID", set(unmerged.view))
        self.fx.write("views", videos[["video_path"]].assign(view="NOT_A_VIEW"))
        with self.assertRaisesRegex(SystemExit, "--view-parents"):
            self.build("bad", "--views", self.fx.paths["views"], "--view-parents")

    def test_exclusion_is_required_and_outputs_stay_outside_the_repository(self):
        with self.assertRaisesRegex(SystemExit, "exclusion"):
            bpm.build(self.fx.args("a", "--exclusion", os.path.join(self.tmp.name, "nope.csv")))
        self.fx.write("empty", pd.DataFrame({"patient_id": []}))
        with self.assertRaisesRegex(SystemExit, "no patient"):
            bpm.build(self.fx.args("b", "--exclusion", self.fx.paths["empty"]))
        with self.assertRaises(SystemExit):
            bpm.build(bpm.parse_args(["--videos", self.fx.paths["videos"], "--targets", self.fx.paths["targets"],
                                      "--patient-splits", self.fx.paths["splits"],
                                      "--exclusion", self.fx.paths["exclusion"],
                                      "--out", os.path.join(REPO_ROOT, "data", "should_not_exist")]))
        self.build("taken", "--clips", "40")
        with self.assertRaisesRegex(SystemExit, "exists"):
            self.build("taken", "--clips", "40")
        self.assertFalse([p for p in os.listdir(self.tmp.name) if ".partial-" in p])

    def test_too_few_labels_fail_the_monitor_check_and_leave_nothing(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            self.build("small", "--clips", "8")
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "small")))
        self.assertFalse([p for p in os.listdir(self.tmp.name) if ".partial-" in p])


if __name__ == "__main__":
    unittest.main()
