# tests/data/test_retrain_manifests.py

"""retrain_manifests.py on synthetic tables: exclusion, selection by study, header screening, first-frame
duplicates, the OTHER cap, view families with sqrt weights, determinism and the atomic, provenance-stamped output.
Identifiers and paths are made up."""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

import retrain_manifests as rm
from build_manifests import REPO_ROOT

HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_LOADER = all(importlib.util.find_spec(m) is not None for m in ("torch", "decord", "boto3"))
GE = "GE Vingmed Ultrasound"
FAMILIES = os.path.join(REPO_ROOT, "configs", "data", "pretrain_view_families.yaml")
FAMILIES_V2 = os.path.join(REPO_ROOT, "configs", "data", "pretrain_view_families_v2.yaml")
V2_CONFIGS = os.path.join(REPO_ROOT, "configs", "train_2_1", "vitb16")
# The output classes of view classifier s5 (view_classifier_v1/runs/s5 merge.json, in output order; the last two
# are blocked), and the label-form options no model outputs yet (evals/view_classifier/classes.py FORM_EXTRAS).
S5_CLASSES = ("A2C", "A2C_LV", "A2C_ZOOM", "A3C", "A3C_LV", "A3C_ZOOM", "A4C", "A4C_LV", "A4C_ZOOM", "A5C",
              "A5C_ZOOM", "PLAX", "PLAX_DEEP", "PLAX_ZOOM", "PLAX_ZOOM_AV", "PSAX_BASAL", "PSAX_MID", "PSAX_APICAL",
              "PSAX_AV", "RVINF", "SUBCOSTAL", "SUPRASTERNAL", "OTHER", "SUBCOSTAL_4C", "SUBCOSTAL_IVC",
              "PLAX_ZOOM_MV", "AORTA_ASC")
FORM_EXTRAS = ("A4C_RV", "PLAX_ZOOM_MV", "RVOT", "AORTA_ASC", "SUBCOSTAL_4C", "SUBCOSTAL_IVC")
V1_VIEWS = ("PSAX", "OTHER", "A4C", "PLAX_ZOOM", "A5C", "PLAX", "A2C", "A4C_ZOOM", "A3C_LV", "PLAX_DEEP",
            "SUBCOSTAL", "A3C", "RVINF", "A2C_LV", "A4C_LV", "A5C_ZOOM", "SUPRASTERNAL", "A3C_ZOOM", "A2C_ZOOM",
            "PSAX_AV")


def clip(pid, sid, view, n, split="train", valid=True, vendor=GE):
    # Videos in the archive layout <root>/<year>/<patient>/<study>/<file> the trainer's overlap check reads.
    return {"patient_id": pid, "study_id": sid, "split": split, "view": view, "in_inclusive": valid,
            "video_path": f"/mp4/2020/{pid}/{sid}/{n}.mp4", "dicom_path": f"/dcm/{pid}/{sid}/{n}.dcm",
            "vendor": vendor}


def header(content="0001", measure=False, source=True, ecg=True, sop="1.2.840.10008.5.1.4.1.1.3.1",
           manufacturer=GE, n_regions=1, region_types="1", status="ok"):
    return {"read_status": status, "image_type": f"DERIVED\\PRIMARY\\\\{content}", "image_content": content,
            "measure_flag": measure, "source_image": source, "ecg": ecg, "sop_class": sop,
            "manufacturer": manufacturer, "n_regions": n_regions, "region_types": region_types}


class Fixture:
    """A base table of 4 train patients (P1 with two studies), one val patient and one excluded train patient,
    with the header and frame-hash pass outputs."""

    def __init__(self, root):
        self.root = root
        rows, heads, frames = [], [], []

        def add(row, hdr=None, frame=None):
            rows.append(row)
            heads.append({"dicom_path": row["dicom_path"], **(hdr or header())})
            sha = frame if frame is not None else hashlib.sha1(row["video_path"].encode()).hexdigest()
            frames.append({"video_path": row["video_path"], "frame_status": "ok", "frame_sha1": sha,
                           "frame_blank": sha == "blank", "height": 10, "width": 10})

        for i in range(4):
            add(clip("P1", "S1", "A4C", i))
        add(clip("P1", "S2", "PLAX", 0))                                  # second study of P1: kept
        add(clip("P1", "S2", "PLAX", 1), frame=hashlib.sha1(b"/mp4/2020/P1/S2/0.mp4").hexdigest())  # duplicate
        add(clip("P1", "S2", "OTHER", 2), header(content="0000", source=False, ecg=False))     # analysis screen
        add(clip("P2", "S3", "OTHER", 0), header(measure=True))                                # measured
        add(clip("P2", "S3", "OTHER", 1), header(content="0041"))                              # 3D / multi-panel
        add(clip("P2", "S3", "A4C", 2), header(content="0011", n_regions=2, region_types="1,2"))  # colour: kept
        add(clip("P2", "S3", "A2C", 3), header(n_regions=2, region_types="1,1"))                # dual B-mode
        add(clip("P2", "S3", "OTHER", 4), header(content="0000", source=False, ecg=False,
                                                 manufacturer="Philips Medical Systems"),
            )                                                                                   # non-GE: kept
        add(clip("P2", "S3", "OTHER", 5), header(sop="1.2.840.10008.5.1.4.1.1.7"))             # secondary capture
        for i in range(6):
            add(clip("P3", "S4", "OTHER", 10 + i))
        add(clip("P3", "S4", "SUBCOSTAL", 20), frame="blank")
        add(clip("P3", "S4", "SUBCOSTAL", 21), frame="blank")                                  # blank: no dedup
        add(clip("P4", "S5", "PSAX", 0))
        add(clip("P4", "S5", "PSAX", 1, valid=False))                                          # base dropped it
        add(clip("P4", "S5", "PSAX", 2))                                                       # in drop list
        add(clip("P5", "S6", "A4C", 0, split="val"))
        add(clip("P6", "S7", "A4C", 0))                                                        # excluded patient
        add(clip("P7", "S8", "A4C", 0))                                                        # excluded via study
        self.base = pd.DataFrame(rows)
        self.paths = {}
        self.write("base", self.base, "parquet")
        self.write("headers", pd.DataFrame(heads), "parquet")
        fr = pd.DataFrame(frames)
        fr.loc[fr.video_path.eq("/mp4/2020/P1/S1/3.mp4"), ["frame_status", "frame_sha1"]] = ["missing", None]
        self.write("frames", fr, "parquet")
        self.write("exclusion", pd.DataFrame({"patient_id": ["'P6'", "P99"]}), "csv")
        self.write("study_map", pd.DataFrame({"study_id": ["S8"], "patient_id": ["P99"]}), "csv")
        self.write("drop", pd.DataFrame({"avi_path": ["/mp4/2020/P4/S5/2.mp4"]}), "csv")

    def write(self, name, df, ext):
        path = os.path.join(self.root, f"{name}.{ext}")
        df.to_parquet(path, index=False) if ext == "parquet" else df.to_csv(path, index=False)
        self.paths[name] = path

    def args(self, out, *extra, exclusion=True, screen=True):
        a = ["build", "--base", self.paths["base"], "--out", os.path.join(self.root, out),
             "--frame-hashes", self.paths["frames"], "--study-map", self.paths["study_map"],
             "--drop-list", f"deid_deleted={self.paths['drop']}"]
        if exclusion:
            a += ["--exclusion", self.paths["exclusion"]]
        if screen:
            a += ["--headers", self.paths["headers"]]
        return rm.parse_args(a + list(extra))


def manifest(path):
    """Read a manifest the way VideoDataset does (space separated, no header: path, label)."""
    return pd.read_csv(path, header=None, delimiter=" ")


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, out="out", *extra, **kw):
        return rm.build(self.fx.args(out, *extra, **kw)), os.path.join(self.tmp.name, out)

    def test_decisions_per_clip(self):
        info, out = self.build()
        clips = pd.read_parquet(os.path.join(out, "clips.parquet")).set_index("video_path")
        reason = clips.drop_reason.to_dict()
        self.assertEqual(reason["/mp4/2020/P5/S6/0.mp4"], "base_split")
        self.assertEqual(reason["/mp4/2020/P4/S5/1.mp4"], "base_not_valid")
        self.assertEqual(reason["/mp4/2020/P6/S7/0.mp4"], "excluded_patient")
        self.assertEqual(reason["/mp4/2020/P7/S8/0.mp4"], "excluded_patient")          # through the study map
        self.assertEqual(reason["/mp4/2020/P4/S5/2.mp4"], "drop_list:deid_deleted")
        self.assertEqual(reason["/mp4/2020/P1/S1/3.mp4"], "video_unavailable")
        self.assertEqual(reason["/mp4/2020/P1/S2/2.mp4"], "analysis_screen")
        self.assertEqual(reason["/mp4/2020/P2/S3/0.mp4"], "measurement_header")
        self.assertEqual(reason["/mp4/2020/P2/S3/1.mp4"], "3d_multipanel")
        self.assertEqual(reason["/mp4/2020/P2/S3/3.mp4"], "multipanel_regions")
        self.assertEqual(reason["/mp4/2020/P2/S3/5.mp4"], "not_ultrasound_image")
        self.assertEqual(reason["/mp4/2020/P1/S2/1.mp4"], "duplicate_first_frame")
        for kept in ("/mp4/2020/P2/S3/2.mp4",            # colour Doppler (tissue + colour regions) stays
                     "/mp4/2020/P2/S3/4.mp4",            # another vendor's '0000' is no evidence alone
                     "/mp4/2020/P3/S4/20.mp4", "/mp4/2020/P3/S4/21.mp4",  # blank first frames are never duplicates
                     "/mp4/2020/P1/S2/0.mp4"):           # the first of the duplicate pair
            self.assertTrue(clips.loc[kept, "keep"], kept)
        # Selection by study: both studies of P1 are in the manifest.
        kept = clips[clips.keep]
        self.assertEqual(sorted(kept[kept.patient_id == "P1"].study_id.unique()), ["S1", "S2"])
        self.assertEqual(info["selection"]["studies_per_patient"]["max"], 2)
        rows = manifest(os.path.join(out, "train.csv"))
        self.assertEqual(sorted(rows[0]), sorted(kept.index))
        self.assertTrue((rows[1] == 0).all())

    def test_provenance_records_inputs_rules_and_counts(self):
        info, out = self.build()
        with open(os.path.join(out, "provenance.json")) as f:
            prov = json.load(f)
        self.assertEqual(prov["inputs"]["exclusion"]["sha256"], rm.sha256(self.fx.paths["exclusion"]))
        self.assertEqual(prov["inputs"]["exclusion"]["patients"], 2)
        self.assertEqual(set(prov["screen"]["rules"]),
                         {r for r, s in rm.SCREEN_RULES.items() if s["default"]})
        self.assertEqual(prov["screen"]["rules"]["analysis_screen"]["version"], "ge_header_v1")
        removed = {w["rule"]: w["removed"] for w in prov["waterfall"]}
        self.assertEqual(removed["excluded_patient"], 2)
        self.assertEqual(sum(removed.values()) + prov["final"]["clips"], len(self.fx.base))
        self.assertEqual(prov["outputs"]["train.csv"]["sha256"], rm.sha256(os.path.join(out, "train.csv")))
        self.assertFalse([p for p in os.listdir(self.tmp.name) if ".partial-" in p])
        self.assertEqual(prov["overlap_check"]["excluded_rows"], 0)
        self.assertEqual(prov["overlap_check"]["manifests"], [os.path.join(out, "train.csv")])

    def test_the_overlap_check_catches_a_patient_the_table_names_differently(self):
        base = self.fx.base.copy()
        base.loc[base.video_path.eq("/mp4/2020/P6/S7/0.mp4"), "patient_id"] = "P8"  # table disagrees with the path
        self.fx.write("base", base, "parquet")
        self.fx.write("exclusion", pd.DataFrame({"patient_id": ["P6", "P5"]}), "csv")  # P5 (val) still matches
        with self.assertRaisesRegex(SystemExit, "overlap check"):
            self.build("a")
        self.assertFalse(os.listdir(self.tmp.name).count("a"))
        self.assertFalse([p for p in os.listdir(self.tmp.name) if ".partial-" in p])

    def test_a_list_that_changed_after_freezing_is_refused(self):
        with open(os.path.join(self.tmp.name, "MANIFEST.json"), "w") as f:
            json.dump({"outputs": {"exclusion.csv": {"sha256": "0" * 64}}}, f)
        with self.assertRaisesRegex(SystemExit, "frozen"):
            self.build("a")

    def test_missing_or_empty_exclusion_stops_the_build(self):
        with self.assertRaisesRegex(SystemExit, "exclusion"):
            rm.build(self.fx.args("a", "--exclusion", os.path.join(self.tmp.name, "nope.csv"), exclusion=False))
        self.fx.write("empty", pd.DataFrame({"patient_id": []}), "csv")
        with self.assertRaisesRegex(SystemExit, "no patient"):
            rm.build(self.fx.args("b", "--exclusion", self.fx.paths["empty"], exclusion=False))
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "a")))
        self.fx.write("other_ids", pd.DataFrame({"patient_id": ["MRN-P6"]}), "csv")  # ids written another way
        with self.assertRaisesRegex(SystemExit, "normalised alike"):
            rm.build(self.fx.args("c", "--exclusion", self.fx.paths["other_ids"], exclusion=False))

    def test_drop_patients_removes_every_clip_of_the_listed_patients(self):
        # The feature-monitor patients (data/build_pretrain_monitor.py): ids compared normalised, like the exclusion.
        self.fx.write("monitor", pd.DataFrame({"patient_id": ["'P3'", "P42"]}), "csv")
        info, out = self.build("a", "--drop-patients", f"monitor={self.fx.paths['monitor']}")
        clips = pd.read_parquet(os.path.join(out, "clips.parquet"))
        p3 = clips[clips.patient_id == "P3"]
        self.assertFalse(p3.keep.any())
        self.assertTrue(p3.drop_reason.eq("drop_patients:monitor").all())
        self.assertFalse(manifest(os.path.join(out, "train.csv"))[0].str.contains("/P3/").any())
        self.assertTrue(clips[clips.patient_id == "P4"].keep.any())  # others untouched
        record = info["inputs"]["drop_patients:monitor"]
        self.assertEqual((record["patients"], record["patients_in_base"]), (2, 1))
        self.assertEqual(record["sha256"], rm.sha256(self.fx.paths["monitor"]))
        removed = {w["rule"]: w["removed"] for w in info["waterfall"]}
        self.assertEqual(removed["drop_patients:monitor"], 8)
        # A list none of whose ids is in the base (written another way) stops the build.
        self.fx.write("monitor_bad", pd.DataFrame({"patient_id": ["MRN-P3"]}), "csv")
        with self.assertRaisesRegex(SystemExit, "normalised alike"):
            self.build("b", "--drop-patients", f"monitor={self.fx.paths['monitor_bad']}")
        self.fx.write("monitor_nocol", pd.DataFrame({"pid": ["P3"]}), "csv")
        with self.assertRaisesRegex(SystemExit, "patient_id"):
            self.build("c", "--drop-patients", f"monitor={self.fx.paths['monitor_nocol']}")

    def test_screening_needs_headers_unless_switched_off(self):
        with self.assertRaisesRegex(SystemExit, "--headers"):
            rm.build(self.fx.args("a", screen=False))
        info = rm.build(self.fx.args("b", "--screen", screen=False))
        self.assertEqual(info["screen"]["rules"], {})

    def test_clips_without_a_header_fail_unless_told(self):
        hd = pd.read_parquet(self.fx.paths["headers"]).iloc[1:]
        self.fx.write("headers", hd, "parquet")
        with self.assertRaisesRegex(SystemExit, "no readable header"):
            self.build("a")
        info, _ = self.build("b", "--unscreened", "drop")
        self.assertIn("header_unavailable", [w["rule"] for w in info["waterfall"]])

    def test_existing_output_and_repository_output_are_refused(self):
        os.makedirs(os.path.join(self.tmp.name, "taken"))
        with self.assertRaisesRegex(SystemExit, "exists"):
            self.build("taken")
        with self.assertRaises(SystemExit):
            rm.build(rm.parse_args(["build", "--base", self.fx.paths["base"], "--exclusion",
                                    self.fx.paths["exclusion"], "--screen", "--out",
                                    os.path.join(REPO_ROOT, "data", "should_not_exist")]))

    def test_other_cap_is_deterministic_and_respects_the_share(self):
        info, out = self.build("a", "--other-cap-share", "0.25")
        clips = pd.read_parquet(os.path.join(out, "clips.parquet"))
        kept = clips[clips.keep]
        self.assertLessEqual((kept.view == "OTHER").mean(), 0.25)
        self.assertGreater((clips.drop_reason == "other_cap").sum(), 0)
        _, out2 = self.build("b", "--other-cap-share", "0.25")
        self.assertEqual(rm.sha256(os.path.join(out, "train.csv")), rm.sha256(os.path.join(out2, "train.csv")))
        _, out3 = self.build("c", "--other-cap-share", "0.25", "--seed", "7")
        self.assertEqual(len(manifest(os.path.join(out3, "train.csv"))), len(kept))

    def test_families_write_one_manifest_each_and_sqrt_weights(self):
        info, out = self.build("a", "--families", FAMILIES, "--frames-per-clip", "16", "32")
        counts = info["families"]["clips"]
        nonempty = [f for f, n in counts.items() if n]
        expected = np.sqrt([counts[f] for f in nonempty])
        for fpc in (16, 32):
            with open(os.path.join(out, f"datasets_snippet_{fpc}f.yaml")) as f:
                snippet = yaml.safe_load(f)
            self.assertEqual(snippet["datasets"], [os.path.join(out, f"train_{f}.csv") for f in nonempty])
            np.testing.assert_allclose(snippet["datasets_weights"], expected / expected.sum(), atol=1e-6)
            self.assertEqual(snippet["dataset_fpcs"], [fpc] * len(nonempty))
            self.assertIn(f"datasets_snippet_{fpc}f.yaml", info["outputs"])
        total = sum(len(manifest(p)) for p in snippet["datasets"])
        self.assertEqual(total, len(manifest(os.path.join(out, "train.csv"))))
        self.assertEqual(info["families"]["frames_per_clip"], [16, 32])
        self.assertEqual(info["inputs"]["families"]["sha256"], rm.sha256(FAMILIES))

    def test_families_need_the_frames_per_clip(self):
        with self.assertRaisesRegex(SystemExit, "--frames-per-clip"):
            self.build("a", "--families", FAMILIES)
        with self.assertRaisesRegex(SystemExit, "only used with --families"):
            self.build("b", "--frames-per-clip", "16")
        with self.assertRaisesRegex(SystemExit, "distinct positive"):
            self.build("c", "--families", FAMILIES, "--frames-per-clip", "16", "16")
        self.assertFalse([p for p in os.listdir(self.tmp.name) if p in ("a", "b", "c")])

    def test_families_v2_map_every_view_classifier_class_and_v1_is_unchanged(self):
        cfg, v2 = rm.load_families(FAMILIES_V2)
        self.assertEqual(cfg["version"], "families_v2_s5")
        self.assertEqual(sorted(set(S5_CLASSES) | set(FORM_EXTRAS) | set(V1_VIEWS)), sorted(v2))
        for view, family in {"PLAX_ZOOM_AV": "plax", "PLAX_ZOOM_MV": "plax", "AORTA_ASC": "plax",
                             "PSAX_BASAL": "psax", "PSAX_MID": "psax", "PSAX_APICAL": "psax",
                             "SUBCOSTAL_4C": "subcostal", "SUBCOSTAL_IVC": "subcostal", "OTHER": "other"}.items():
            self.assertEqual(v2[view], family, view)
        v1_cfg, v1 = rm.load_families(FAMILIES)
        self.assertEqual(v1_cfg["version"], "families_v1_20view")
        self.assertEqual(sorted(v1), sorted(V1_VIEWS))
        self.assertEqual({v: v2[v] for v in v1}, v1)  # the 20 old classes keep their family
        self.assertEqual(list(cfg["families"]), list(v1_cfg["families"]))
        self.assertEqual(cfg["weighting"], v1_cfg["weighting"])

    def test_s5_labels_build_with_families_v2(self):
        rng = np.random.default_rng(0)
        views = self.fx.base[["video_path"]].assign(view=rng.choice(S5_CLASSES[:25], len(self.fx.base)))
        self.fx.write("views", views, "parquet")
        with self.assertRaisesRegex(SystemExit, "does not map views"):
            self.build("a", "--views", self.fx.paths["views"], "--families", FAMILIES, "--frames-per-clip", "16")
        info, out = self.build("b", "--views", self.fx.paths["views"], "--families", FAMILIES_V2,
                               "--frames-per-clip", "16")
        self.assertEqual(info["families"]["families_version"], "families_v2_s5")
        self.assertEqual(sum(info["families"]["clips"].values()), info["final"]["clips"])

    def test_missing_view_labels_can_be_dropped_and_counted_up_to_a_limit(self):
        views = self.fx.base[["video_path", "view"]]
        # The last is a val clip.
        unlabelled = ["/mp4/2020/P1/S1/0.mp4", "/mp4/2020/P3/S4/10.mp4", "/mp4/2020/P5/S6/0.mp4"]
        self.fx.write("views", views[~views.video_path.isin(unlabelled)], "parquet")
        with self.assertRaisesRegex(SystemExit, "2 kept clips have no view label, more than --drop-missing-views 1"):
            self.build("a", "--views", self.fx.paths["views"], "--drop-missing-views", "1")
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "a")))
        info, out = self.build("b", "--views", self.fx.paths["views"], "--drop-missing-views", "2")
        clips = pd.read_parquet(os.path.join(out, "clips.parquet")).set_index("video_path")
        self.assertEqual(clips.loc[unlabelled[:2], "drop_reason"].tolist(), ["view_missing"] * 2)
        self.assertEqual(clips.loc[unlabelled[2], "drop_reason"], "base_split")  # removed earlier: not counted
        self.assertFalse(manifest(os.path.join(out, "train.csv"))[0].isin(unlabelled).any())
        removed = {w["rule"]: w["removed"] for w in info["waterfall"]}
        self.assertEqual(removed["view_missing"], 2)
        self.assertEqual(info["view_labels"]["policy"], "drop")
        self.assertEqual(info["view_labels"]["kept_clips_without_label"], 2)
        self.assertEqual(info["view_labels"]["max_dropped"], 2)
        self.assertNotIn("<missing>", info["final"]["views"])
        with self.assertRaisesRegex(SystemExit, "pass one"):
            self.build("c", "--views", self.fx.paths["views"], "--drop-missing-views", "2",
                       "--allow-missing-views")
        # Every clip labelled: the option drops nothing.
        self.fx.write("views", views, "parquet")
        info, _ = self.build("d", "--views", self.fx.paths["views"], "--drop-missing-views", "0")
        self.assertEqual({w["rule"]: w["removed"] for w in info["waterfall"]}["view_missing"], 0)

    @unittest.skipUnless(HAS_LOADER, "torch, decord or boto3 not installed")
    def test_the_snippet_passes_the_loader_checks_of_a_v2_config(self):
        from src.datasets.data_manager import init_data
        from src.datasets.utils.weighted_sampler import DistributedWeightedSampler

        def loader(data):  # the arguments app/vjepa_2_1/train.py passes, on CPU with no worker
            return init_data(data=data["dataset_type"], root_path=data["datasets"], batch_size=2, training=True,
                             dataset_fpcs=data["dataset_fpcs"], fps=data["fps"], transform=None, rank=0,
                             world_size=1, datasets_weights=data.get("datasets_weights"), collator=None,
                             num_workers=0, pin_mem=False, persistent_workers=False, in_order=True,
                             temporal_padding=data["temporal_padding"], log_dir=None)

        info, out = self.build("a", "--families", FAMILIES_V2, "--frames-per-clip", "16", "32")
        for fpc, config in ((16, "pretrain-v2-scratch-od4-16f-8fps-lr2e-4.yaml"),
                            (32, "pretrain-v2-scratch-od4-32f-12fps-lr2e-4.yaml")):
            with self.subTest(frames=fpc):
                with open(os.path.join(V2_CONFIGS, config)) as f:
                    data = yaml.safe_load(f)["data"]
                with open(os.path.join(out, f"datasets_snippet_{fpc}f.yaml")) as f:
                    snippet = yaml.safe_load(f)
                self.assertEqual(data["dataset_fpcs"], [fpc])
                self.assertGreater(len(snippet["datasets"]), 1)
                # The manifests and weights alone leave dataset_fpcs at length 1: the loader refuses them.
                with self.assertRaisesRegex(ValueError, "Frames per clip"):
                    loader({**data, **{k: snippet[k] for k in ("datasets", "datasets_weights")}})
                merged = {**data, **snippet}
                self.assertEqual(max(merged["dataset_fpcs"]), fpc)  # the model's max_num_frames is unchanged
                data_loader, sampler = loader(merged)
                dataset = data_loader.dataset
                self.assertEqual(dataset.dataset_fpcs, [fpc] * len(snippet["datasets"]))
                self.assertEqual(dataset.num_samples_per_dataset,
                                 [info["families"]["clips"][os.path.basename(p)[len("train_"):-len(".csv")]]
                                  for p in snippet["datasets"]])
                self.assertEqual(len(dataset.sample_weights), len(dataset.samples))
                self.assertIsInstance(sampler, DistributedWeightedSampler)
                # One pass of the sampler draws len(dataset) indices with replacement.
                sampler.set_epoch(0)
                self.assertEqual(len(list(sampler)), len(dataset))
                self.assertEqual(len(data_loader), len(dataset) // 2)

    def test_new_view_labels_replace_the_base_and_unmapped_views_stop_the_build(self):
        views = self.fx.base[["video_path"]].assign(predicted_class="A4C")
        views.loc[views.video_path.eq("/mp4/2020/P1/S1/0.mp4"), "predicted_class"] = "PSAX_MV"
        self.fx.write("views", views, "csv")
        with self.assertRaisesRegex(SystemExit, "PSAX_MV"):
            self.build("a", "--views", self.fx.paths["views"], "--views-column", "predicted_class",
                       "--families", FAMILIES, "--frames-per-clip", "16")
        info, out = self.build("b", "--views", self.fx.paths["views"], "--views-column", "predicted_class")
        clips = pd.read_parquet(os.path.join(out, "clips.parquet"))
        self.assertEqual(clips.loc[clips.video_path.eq("/mp4/2020/P1/S1/0.mp4"), "view"].item(), "PSAX_MV")
        self.assertIn("base_view", clips)

    def test_missing_view_labels_fail_unless_allowed(self):
        views = self.fx.base[["video_path", "view"]].iloc[1:]
        self.fx.write("views", views, "csv")
        with self.assertRaisesRegex(SystemExit, "no view label"):
            self.build("a", "--views", self.fx.paths["views"])
        info, _ = self.build("b", "--views", self.fx.paths["views"], "--allow-missing-views")
        self.assertIn("<missing>", info["final"]["views"])


class PassTest(unittest.TestCase):
    def test_parts_are_reused_on_a_rerun(self):
        calls = []

        def mapper(fn, chunk):
            calls.append(len(chunk))
            return [{"frame_status": "ok", "frame_sha1": p, "frame_blank": False, "height": 1, "width": 1}
                    for p in chunk]

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "frames.parquet")
            items = [f"/mp4/{i}.mp4" for i in range(25)]
            t1 = rm.run_pass("frame-hash", items, out, 1, chunk_rows=10, mapper=mapper)
            self.assertEqual(calls, [10, 10, 5])
            os.remove(next(os.path.join(out + ".parts", p) for p in sorted(os.listdir(out + ".parts"))))
            t2 = rm.run_pass("frame-hash", items, out, 1, chunk_rows=10, mapper=mapper)
            self.assertEqual(calls, [10, 10, 5, 10])
            pd.testing.assert_frame_equal(t1, t2)
            self.assertEqual(list(t2.video_path), items)
            with open(out + ".info.json") as f:
                self.assertEqual(json.load(f)["rows"], 25)

    def test_pass_items_are_the_valid_rows_of_the_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(tmp)
            items = rm.pass_items(fx.paths["base"], "dicom_path", ["train"], "in_inclusive")
            self.assertNotIn("/dcm/P5/S6/0.dcm", items)
            self.assertNotIn("/dcm/P4/S5/1.dcm", items)
            self.assertEqual(items, sorted(items))

    @unittest.skipUnless(HAS_PYDICOM, "pydicom not installed")
    def test_header_read_matches_clip_screen(self):
        import pydicom
        from pydicom.dataset import Dataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian

        import clip_screen

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.dcm")
            ds = Dataset()
            ds.file_meta = FileMetaDataset()
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
            ds.file_meta.MediaStorageSOPInstanceUID = "1.2.3.4"
            ds.ImageType = ["DERIVED", "PRIMARY", "", "0000", "MEASURE"]
            ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
            ds.Manufacturer = GE
            regions = []
            for t in (1, 2):
                r = Dataset()
                r.RegionDataType = t
                regions.append(r)
            ds.SequenceOfUltrasoundRegions = regions
            pydicom.dcmwrite(path, ds, enforce_file_format=True)
            got = rm.read_header(path)
            ref = clip_screen.dicom_header_evidence(path)
            self.assertEqual(got["image_content"], ref["dicom_image_content"])
            self.assertEqual(got["measure_flag"], ref["dicom_measure_flag"])
            self.assertEqual(got["source_image"], ref["dicom_source_image"])
            self.assertEqual(got["ecg"], ref["dicom_ecg"])
            self.assertEqual(got["sop_class"], ref["dicom_sop_class"])
            self.assertEqual((got["n_regions"], got["region_types"]), (2, "1,2"))
            self.assertEqual(rm.read_header(os.path.join(tmp, "missing.dcm")), {"read_status": "missing"})

    @unittest.skipUnless(HAS_CV2, "cv2 not installed")
    def test_first_frame_hash_and_blank(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            def write(name, value):
                path = os.path.join(tmp, name)
                w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
                rng = np.random.default_rng(0)
                for _ in range(3):
                    w.write(np.full((32, 32, 3), value, np.uint8) if value is not None
                            else rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
                w.release()
                return path

            a, b, black = write("a.avi", None), write("b.avi", None), write("c.avi", 0)
            ha, hb, hc = rm.first_frame(a), rm.first_frame(b), rm.first_frame(black)
            if ha["frame_status"] != "ok":
                self.skipTest("this cv2 build cannot write/read MJPG")
            self.assertEqual(ha["frame_sha1"], hb["frame_sha1"])
            self.assertFalse(ha["frame_blank"])
            self.assertTrue(hc["frame_blank"])
            self.assertEqual(rm.first_frame(os.path.join(tmp, "none.mp4")), {"frame_status": "missing"})


if __name__ == "__main__":
    unittest.main()
