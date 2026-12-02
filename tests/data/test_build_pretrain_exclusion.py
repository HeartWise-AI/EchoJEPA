# tests/data/test_build_pretrain_exclusion.py

"""Tests for the frozen pretraining exclusion list builder. Synthetic identifiers and paths only."""

import json
import os
import tempfile
import unittest

import pandas as pd
import yaml

import build_pretrain_exclusion as bpe
from src.datasets.utils.exclusion_check import sha256_file


def write_csv(path, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


class Fixture:
    """A small world: archive split, a study-only eval set, a still table, metadata with 2025 studies."""

    def __init__(self, root, shuffle=False):
        self.root = root
        order = (lambda rows: list(reversed(rows))) if shuffle else (lambda rows: rows)
        self.splits = write_csv(os.path.join(root, "patient_splits.csv"), order([
            ["0101", "train"], ["102", "val"], ["'103'", "test"], ["104", "train"], ["105", "train"],
            ["106", "train"],
        ]), ["patient_id", "split"])
        # Metadata index: patient 104 has a 2019 study and a 2025 study; 106 only older studies.
        self.index = write_csv(os.path.join(root, "index.csv"), order([
            ["104", "1.1", "2019"], ["104", "1.2", "2025"], ["104", "1.2", "2025"], ["106", "1.3", "2018"],
            ["105", "1.4", "2020"], ["'0102'", "1.5", "2015"], ["101.0", "1.6", "2012"], ["107", "1.7", "2016"],
        ]), ["patient_id", "study_uid", "year"])
        # An evaluation set naming only studies (resolved with the index).
        self.study_only = write_csv(os.path.join(root, "as_labels.csv"), order([
            ["1.6", "val"], ["1.3", "train"], ["1.7", "test"],
        ]), ["study_id", "split"])
        # A still table whose patient is the path folder; its own val/test is a hash split, only test_temporal held.
        self.stills = write_csv(os.path.join(root, "stills.csv"), order([
            ["/r/2025/108/9.1/a.png", "test_temporal"], ["/r/2021/105/1.4/b.png", "val"],
        ]), ["png_path", "split"])
        self.folders = os.path.join(root, "MP4_2025")
        for name in ("104", "0109"):
            os.makedirs(os.path.join(self.folders, name))
        self.config = os.path.join(root, "sources.yaml")
        with open(self.config, "w") as f:
            yaml.safe_dump(self.config_dict(), f)

    def config_dict(self):
        return {
            "study_maps": [{"path": self.index, "patient_column": "patient_id", "study_column": "study_uid"}],
            "sources": [
                {"label": "archive", "path": self.splits, "held": ["val", "test"], "patient_column": "patient_id"},
                {"label": "as10k", "path": self.study_only, "held": ["val", "test"], "study_column": "study_id"},
                {"label": "stills", "path": self.stills, "held": ["test_temporal"], "path_column": "png_path"},
                {"label": "year2025", "kind": "temporal", "path": self.index, "patient_column": "patient_id",
                 "year_column": "year", "study_column": "study_uid", "min_year": 2025},
                {"label": "mp4_2025", "kind": "folders", "path": self.folders},
            ],
        }


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, "in"))
        self.fx = Fixture(os.path.join(self.root, "in"))
        self.out = os.path.join(self.root, "out")

    def tearDown(self):
        self.tmp.cleanup()

    def run_build(self, version="v1", config=None):
        return bpe.main(["--config", config or self.fx.config, "--out-root", self.out, "--version", version])

    def test_lists_every_held_patient_with_its_reasons(self):
        final = self.run_build()
        table = pd.read_csv(os.path.join(final, "exclusion_patients.csv"), dtype=str)
        self.assertEqual(list(table.columns), ["patient_id", "sources"])
        reasons = dict(zip(table.patient_id, table.sources))
        self.assertEqual(set(reasons), {"101", "102", "103", "104", "107", "108", "109"})
        self.assertEqual(reasons["102"], "archive:val")
        self.assertEqual(reasons["103"], "archive:test")
        self.assertEqual(reasons["101"], "as10k:val")  # study 1.6 -> patient 101.0 -> 101
        self.assertEqual(reasons["107"], "as10k:test")
        self.assertEqual(reasons["104"], "mp4_2025:folder;year2025:from_2025")  # earlier 2019 study excluded too
        self.assertEqual(reasons["108"], "stills:test_temporal")
        self.assertNotIn("105", reasons)  # stills `val` is not held for that table
        self.assertNotIn("106", reasons)

    def test_manifest_records_inputs_counts_and_output_checksums(self):
        final = self.run_build()
        with open(os.path.join(final, "MANIFEST.json")) as f:
            m = json.load(f)
        self.assertEqual(m["version"], "v1")
        out = m["outputs"]["exclusion_patients.csv"]
        self.assertEqual(out["sha256"], sha256_file(os.path.join(final, "exclusion_patients.csv")))
        self.assertEqual(out["rows"], 7)
        self.assertEqual(m["outputs"]["study_patient_map.csv"]["sha256"],
                         sha256_file(os.path.join(final, "study_patient_map.csv")))
        self.assertEqual(m["sources"]["archive"]["input"]["sha256"], sha256_file(self.fx.splits))
        self.assertEqual(m["sources"]["archive"]["patients"], 2)
        self.assertEqual(m["sources"]["year2025"]["patients"], 1)
        self.assertEqual(m["sources"]["year2025"]["studies_before_min_year"], 1)
        self.assertEqual(m["sources"]["as10k"]["patient_found_by"]["study_map"], 2)
        self.assertEqual(m["study_maps"][0]["sha256"], sha256_file(self.fx.index))
        self.assertIn("leading zeros", m["normalisation"])
        self.assertEqual(m["totals"]["patients"], 7)

    def test_study_map_is_normalised(self):
        final = self.run_build()
        smap = pd.read_csv(os.path.join(final, "study_patient_map.csv"), dtype=str)
        self.assertEqual(list(smap.columns), ["study_id", "patient_id"])
        self.assertEqual(dict(zip(smap.study_id, smap.patient_id))["1.5"], "102")
        self.assertEqual(len(smap), 7)

    def test_existing_version_is_refused_and_a_new_version_is_written(self):
        first = self.run_build()
        before = sha256_file(os.path.join(first, "exclusion_patients.csv"))
        with self.assertRaises(SystemExit):
            self.run_build()
        self.assertEqual(sha256_file(os.path.join(first, "exclusion_patients.csv")), before)
        second = self.run_build("v2")
        self.assertNotEqual(first, second)
        self.assertEqual([n for n in os.listdir(self.out) if n.startswith(".")], [])  # no temp folder left

    def test_output_is_deterministic_under_input_order(self):
        a = self.run_build("a")
        other = os.path.join(self.root, "shuffled")
        os.makedirs(other)
        fx2 = Fixture(other, shuffle=True)
        b = bpe.main(["--config", fx2.config, "--out-root", self.out, "--version", "b"])
        for name in ("exclusion_patients.csv", "study_patient_map.csv"):
            self.assertEqual(sha256_file(os.path.join(a, name)), sha256_file(os.path.join(b, name)), name)

    def test_unresolved_held_rows_stop_the_build(self):
        write_csv(self.fx.study_only, [["9.9", "test"], ["1.6", "val"]], ["study_id", "split"])
        with self.assertRaises(SystemExit) as ctx:
            self.run_build()
        self.assertIn("as10k", str(ctx.exception))
        cfg = self.fx.config_dict()
        cfg["sources"][1]["max_unresolved"] = 1
        path = os.path.join(self.root, "lenient.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f)
        self.run_build("v1", config=path)

    def test_config_errors(self):
        for mutate in (
            lambda c: c["sources"][0].update(held=["train", "val"]),
            lambda c: c["sources"][1].update(label="archive"),
            lambda c: c["sources"][0].update(label="a:b"),
            lambda c: c["sources"][3].pop("min_year"),
            lambda c: c["sources"][0].pop("patient_column"),
            lambda c: c["sources"][4].update(kind="other"),
        ):
            cfg = self.fx.config_dict()
            mutate(cfg)
            path = os.path.join(self.root, "bad.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(cfg, f)
            with self.assertRaises(SystemExit):
                bpe.load_config(path)

    def test_out_root_inside_repository_is_refused(self):
        with self.assertRaises(SystemExit):
            bpe.main(["--config", self.fx.config, "--out-root", os.path.join(bpe.REPO, "tmp_exclusion_out"),
                      "--version", "v1"])
        self.assertFalse(os.path.exists(os.path.join(bpe.REPO, "tmp_exclusion_out")))

    def test_patient_from_video_path_in_metadata(self):
        # A metadata index whose patient column is empty: the patient is the folder of the video path.
        index = write_csv(os.path.join(self.root, "paths.csv"), [
            ["", "/v/2019/301/3.1/0001.mp4", "3.1", "2019"], ["", "/v/2025/301/3.2/0001.mp4", "3.2", "2025"],
            ["", "/v/2024/302/3.3/0001.mp4", "3.3", "2024"],
        ], ["patient_id", "video_path", "study_uid", "year"])
        labels = write_csv(os.path.join(self.root, "labels.csv"), [["3.3", "test"]], ["study_id", "split"])
        cfg = {"study_maps": [{"path": index, "path_column": "video_path", "study_column": "study_uid"}],
               "sources": [{"label": "t", "kind": "temporal", "path": index, "patient_column": "patient_id",
                            "path_column": "video_path", "study_column": "study_uid", "year_column": "year",
                            "min_year": 2025},
                           {"label": "lab", "path": labels, "held": ["test"], "study_column": "study_id"}]}
        cfg_path = os.path.join(self.root, "paths.yaml")
        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg, f)
        final = self.run_build(config=cfg_path)
        table = pd.read_csv(os.path.join(final, "exclusion_patients.csv"), dtype=str)
        self.assertEqual(dict(zip(table.patient_id, table.sources)), {"301": "t:from_2025", "302": "lab:test"})
        with open(os.path.join(final, "MANIFEST.json")) as f:
            m = json.load(f)
        self.assertEqual(m["sources"]["t"]["studies_before_min_year"], 1)
        self.assertEqual(m["sources"]["t"]["patient_found_by"]["path_column"], 3)

    def test_held_all_takes_every_row(self):
        path = write_csv(os.path.join(self.root, "fresh.csv"), [["201"], ["0202"]], ["patient_id"])
        cfg = {"sources": [{"label": "fresh_test", "path": path, "held": "all", "patient_column": "patient_id"}]}
        cfg_path = os.path.join(self.root, "fresh.yaml")
        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg, f)
        final = self.run_build(config=cfg_path)
        table = pd.read_csv(os.path.join(final, "exclusion_patients.csv"), dtype=str)
        self.assertEqual(list(table.patient_id), ["201", "202"])
        self.assertEqual(set(table.sources), {"fresh_test:all"})


if __name__ == "__main__":
    unittest.main()
