# tests/datasets/test_clip_conditioning.py

"""The ids of the predictor-only conditioning (src/datasets/utils/clip_conditioning.py) and how the loader delivers
them: the vocabularies follow the view classes of evals/view_classifier/classes.py and the acquisition index's
categories; the labels table is read strictly; `VideoDataset(conditioning_labels=...)` returns each row's
[view id, acquisition id, kind id] as its label, for video and image rows alike, and the mask collator batches the
ids with their clips per clip length; a manifest whose video rows have no known view is refused, a stills manifest
without views is not; without the option the labels are the manifest's, as before."""

import logging
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from app.radar import ontology
from evals.view_classifier import classes as vc
from src.datasets.data_manager import init_data
from src.datasets.utils import clip_conditioning as cc
from src.datasets.video_dataset import VideoDataset
from src.masks.multiseq_multiblock3d import MaskCollator

PNG, MP4 = ".png", ".mp4"
# The four classes the s5 config adds to NEW_CLASSES (27 outputs; tests/models/test_view_classifier_s5.py).
S5_EXTRA = ("SUBCOSTAL_4C", "SUBCOSTAL_IVC", "PLAX_ZOOM_MV", "AORTA_ASC")


class TestVocabularies(unittest.TestCase):

    def test_views_are_the_deployed_parent_classes_from_the_one_class_definition(self):
        self.assertEqual(cc.VIEWS, ontology.VIEWS)
        self.assertEqual(set(cc.VIEWS), set(vc.OLD_CLASSES))
        parents = {**{c: vc.PARENT[c] for c in vc.NEW_CLASSES}, **vc.FORM_EXTRAS}
        for name, parent in parents.items():
            with self.subTest(view=name):
                self.assertEqual(cc.view_id(name), cc.VIEWS.index(parent))
        self.assertEqual(cc.VIEWS[cc.view_id("AORTA_ASC")], vc.FORM_EXTRAS["AORTA_ASC"])
        self.assertEqual(cc.VIEWS[cc.view_id("RVOT")], vc.FORM_EXTRAS["RVOT"])
        for name in (*vc.NEW_CLASSES, *S5_EXTRA):   # every s5 output has an id
            self.assertLess(cc.view_id(name), cc.NUM_VIEWS)
        for name in vc.OLD_CLASSES:
            self.assertEqual(cc.VIEWS[cc.view_id(name)], name)

    def test_acquisitions_are_the_index_categories(self):
        self.assertEqual((*cc.ACQUISITIONS, cc.UNKNOWN), ontology.ACQUISITION_CATEGORIES)
        self.assertEqual([cc.acquisition_id(a) for a in cc.ACQUISITIONS], list(range(cc.NUM_ACQUISITIONS)))

    def test_missing_is_unknown_and_other_names_are_refused(self):
        for missing in ("", None, "unknown", "<missing>", " "):
            self.assertEqual(cc.view_id(missing), cc.UNKNOWN_VIEW)
            self.assertEqual(cc.acquisition_id(missing), cc.UNKNOWN_ACQUISITION)
        self.assertEqual(cc.UNKNOWN_IDS, (20, 5, 2))
        self.assertEqual((cc.kind_id("/a/b.png"), cc.kind_id("/a/b.JPG"), cc.kind_id("/a/b.mp4")), (1, 1, 0))
        for bad in ("a4c", "PSAX_LEVEL", "unsure"):
            with self.assertRaises(cc.ConditioningError):
                cc.view_id(bad)
        with self.assertRaises(cc.ConditioningError):
            cc.acquisition_id("cw")   # still modes are mapped by data/retrain_conditioning.py, not here

    def test_config_section(self):
        self.assertIsNone(cc.from_config(None))
        self.assertEqual(cc.from_config({"labels": "/x/c.csv"}),
                         {"labels": "/x/c.csv", "unknown_prob": 0.3, "accept_new_labels": False})
        for bad, message in (({"labels": "/your_conditioning/c.csv"}, "placeholder"),
                             ({"labels": "/x/c.csv", "unknown_prob": 1.0}, r"\[0, 1\)"),
                             ({"labels": "/x/c.csv", "unknown_prob": True}, r"\[0, 1\)"),
                             ({"labels": "/x/c.csv", "views": ["A4C"]}, "unknown keys"),
                             ({"labels": "/x/c.csv", "accept_new_labels": "yes"}, "true or false"),
                             ({}, "path of the labels table"), ([1], "mapping"), (False, "mapping")):
            with self.subTest(cfg=bad), self.assertRaisesRegex(cc.ConditioningError, message):
                cc.from_config(bad)


class Files(unittest.TestCase):
    """A video manifest (two rows), a stills manifest (two PNG rows) and a labels table."""

    @classmethod
    def setUpClass(cls):
        import cv2

        logging.disable(logging.INFO)
        cls.root = tempfile.mkdtemp(prefix="clip_conditioning_")
        cls.videos = [os.path.join(cls.root, "2022", "1", "st", f"clip{i}{MP4}") for i in range(2)]
        cls.stills = [os.path.join(cls.root, "2022", "1", "st", f"s{i}{PNG}") for i in range(2)]
        os.makedirs(os.path.dirname(cls.stills[0]))
        for p in cls.stills:
            cv2.imwrite(p, np.full((30, 40, 3), 80, np.uint8))
        cls.video_csv, cls.stills_csv = os.path.join(cls.root, "train.csv"), os.path.join(cls.root, "stills.csv")
        for path, rows in ((cls.video_csv, cls.videos), (cls.stills_csv, cls.stills)):
            with open(path, "w") as f:
                f.writelines(f"{r} 0\n" for r in rows)
        cls.labels = os.path.join(cls.root, "conditioning.csv")
        # The second video is not in the table: unknown / unknown.
        pd.DataFrame({"path": [cls.videos[0], cls.stills[0], cls.stills[1]],
                      "view": ["PSAX_MID", "", "unknown"],
                      "acquisition": ["color_flow", "spectral_doppler", "mmode"]}).to_csv(cls.labels, index=False)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)
        shutil.rmtree(cls.root, ignore_errors=True)

    def dataset(self, **kw):
        ds = VideoDataset(data_paths=[self.video_csv, self.stills_csv], dataset_fpcs=[4, 2], fps=12, frame_step=None,
                          datasets_weights=[0.9, 0.1], **kw)
        ds.loadvideo_decord = lambda uri, fpc: (np.full((fpc, 30, 40, 3), 77, np.uint8), [np.arange(fpc)])
        return ds


class TestLabelsTable(Files):

    def write(self, frame):
        path = os.path.join(self.root, "bad.csv")
        frame.to_csv(path, index=False)
        return path

    def test_table_is_read_strictly(self):
        paths, ids, digest = cc.load_labels(self.labels)
        self.assertEqual(list(paths), [self.videos[0], *self.stills])
        self.assertEqual(ids.tolist(), [[cc.VIEWS.index("PSAX"), 1], [20, 2], [20, 3]])
        self.assertEqual(len(digest), 64)
        base = pd.read_csv(self.labels, dtype=str, keep_default_na=False)
        cases = {"twice": pd.concat([base, base.iloc[:1]]),
                 "no columns": base.drop(columns=["acquisition"]),
                 r"View names outside the vocabulary .*: ZOOM \(1\)": base.assign(view=["ZOOM", "", ""])}
        for message, frame in cases.items():
            with self.subTest(case=message), self.assertRaisesRegex(cc.ConditioningError, message):
                cc.load_labels(self.write(frame))
        with self.assertRaisesRegex(cc.ConditioningError, "no readable file"):
            cc.load_labels(os.path.join(self.root, "missing.csv"))


class TestDataset(Files):

    def test_without_the_option_labels_are_the_manifests(self):
        ds = self.dataset()
        self.assertIsNone(ds.conditioning_ids)
        self.assertEqual(ds[0][1], 0)
        self.assertEqual(ds[2][1], 0)

    def test_video_and_image_rows_carry_their_ids(self):
        ds = self.dataset(conditioning_labels=self.labels)
        expected = [[cc.VIEWS.index("PSAX"), 1, 0], [20, 5, 0], [20, 2, 1], [20, 3, 1]]
        for i, want in enumerate(expected):
            with self.subTest(row=i):
                buffer, label, clip_indices = ds[i]
                self.assertEqual(label.dtype, np.int64)
                self.assertEqual(label.tolist(), want)
                self.assertEqual(len(clip_indices[-1]), 4 if i < 2 else 2)
        manifests = ds.conditioning_summary["manifests"]
        self.assertEqual([(m["rows"], m["labelled"], m["view_known"], m["acquisition_known"], m["stills"])
                          for m in manifests], [(2, 1, 1, 1, 0), (2, 2, 0, 2, 2)])
        self.assertEqual(manifests[0]["views"], {"PSAX": 1, "unknown": 1})
        self.assertEqual(manifests[1]["acquisitions"], {"spectral_doppler": 1, "mmode": 1})
        self.assertNotIn(self.root, str(ds.conditioning_summary))   # counts only, no paths

    def test_ids_stay_with_their_clips_through_the_collator(self):
        ds = self.dataset(conditioning_labels=self.labels)
        collator = MaskCollator([{"spatial_scale": [0.15, 0.15], "temporal_scale": [1.0, 1.0],
                                  "aspect_ratio": [0.75, 1.5], "num_blocks": 2}], [4, 2], crop_size=32,
                                patch_size=16, tubelet_size=2)
        ds.transform = lambda clip: torch.zeros(3, clip.shape[0], 32, 32)
        groups = collator([ds[2], ds[0], ds[3], ds[1]])
        (videos, _, _), (stills, _, _) = groups
        self.assertEqual(videos[0][0].shape[2], 4)
        self.assertEqual(videos[1].tolist(), [[cc.VIEWS.index("PSAX"), 1, 0], [20, 5, 0]])
        self.assertEqual(stills[0][0].shape[2], 2)
        self.assertEqual(stills[1].tolist(), [[20, 2, 1], [20, 3, 1]])

    def test_a_manifest_the_table_does_not_name_is_refused(self):
        other = os.path.join(self.root, "other.csv")
        pd.DataFrame({"path": ["/elsewhere/x.mp4"], "view": ["A4C"], "acquisition": ["bmode"]}).to_csv(
            other, index=False)
        with self.assertRaisesRegex(cc.ConditioningError, r"no row of the manifests \[0, 1\]"):
            self.dataset(conditioning_labels=other)

    def test_video_rows_without_any_known_view_are_refused_stills_are_not(self):
        # Every row is in the table (the builder writes every manifest row), but the views were joined on paths
        # written differently: all unknown. Refused for the video manifest; the stills manifest has no view anyway.
        no_views = os.path.join(self.root, "no_views.csv")
        pd.DataFrame({"path": [*self.videos, *self.stills], "view": ["", "", "", ""],
                      "acquisition": ["bmode", "bmode", "mmode", "mmode"]}).to_csv(no_views, index=False)
        with self.assertRaisesRegex(cc.ConditioningError, r"No video row of the manifests \[0\]"):
            self.dataset(conditioning_labels=no_views)
        stills_only = VideoDataset(data_paths=[self.stills_csv], dataset_fpcs=[2], fps=12, frame_step=None,
                                   conditioning_labels=no_views)
        self.assertEqual(stills_only.conditioning_summary["manifests"][0]["view_known"], 0)

    def test_init_data_passes_the_table_to_video_datasets_only(self):
        loader, _ = init_data(batch_size=2, data="VideoDataset", root_path=[self.video_csv, self.stills_csv],
                              dataset_fpcs=[4, 2], fps=12, datasets_weights=[0.9, 0.1], num_workers=0,
                              conditioning_labels=self.labels)
        self.assertIsNotNone(loader.dataset.conditioning_ids)
        with self.assertRaisesRegex(ValueError, "only supported by VideoDataset"):
            init_data(batch_size=2, data="ImageNet", conditioning_labels=self.labels)

    def test_run_record_entry(self):
        self.assertIsNone(cc.run_record_entry(None))
        entry = cc.run_record_entry({"labels": self.labels, "unknown_prob": 0.3})
        self.assertEqual(entry["version"], cc.VERSION)
        self.assertEqual(entry["labels_sha256"], cc.load_labels(self.labels)[2])
        self.assertEqual(cc.run_record_entry({"labels": "/nowhere.csv"})["error"], "FileNotFoundError")


if __name__ == "__main__":
    unittest.main()
