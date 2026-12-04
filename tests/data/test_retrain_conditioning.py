"""data/retrain_conditioning.py on synthetic manifests: every training row gets a view (s5 label merged to its
parent class; stills and unlabelled clips `unknown`) and an acquisition (the index's effective category for videos,
the still mode for stills); names outside the vocabularies stop the build, and so does a manifest left without any
known view (video rows) or acquisition, unless asked; outputs stay outside the repository and are never
overwritten, and the trainer's reader and loader accept the table."""
import json
import os
import shutil
import tempfile
import unittest

import pandas as pd

import retrain_conditioning as rcond
from build_manifests import REPO_ROOT
from src.datasets.utils import clip_conditioning as cc

PNG, MP4 = ".png", ".mp4"


class TestBuild(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="retrain_conditioning_")
        self.addCleanup(shutil.rmtree, self.root, True)
        v = lambda i: os.path.join(self.root, "2022", "1", "st", f"clip{i}{MP4}")  # noqa: E731
        s = lambda i: os.path.join(self.root, "2022", "1", "st", f"still{i}{PNG}")  # noqa: E731
        self.videos, self.stills = [v(i) for i in range(5)], [s(i) for i in range(3)]
        self.manifests = [self.write_manifest("train_psax.csv", self.videos[:3]),
                          self.write_manifest("train_other.csv", self.videos[3:]),
                          self.write_manifest("stills.csv", self.stills)]
        self.views = os.path.join(self.root, "clips.parquet")
        pd.DataFrame({"video_path": self.videos[:4] + ["/elsewhere/x.mp4"],
                      "view": ["PSAX_MID", "PSAX_AV", "RVOT", "OTHER", "A4C"],
                      "keep": True}).to_parquet(self.views)
        self.acq = os.path.join(self.root, "videos.csv")
        pd.DataFrame({"video_path": self.videos,
                      "acq_category": ["bmode", "bmode", "color_flow", "spectral_doppler", ""],
                      "acq_confidence": ["header", "header", "header", "header", "unknown"],
                      "acq_vendor_validated": ["True", "False", "True", "True", ""]}).to_csv(self.acq, index=False)
        self.kept = os.path.join(self.root, "stills_kept.parquet")
        # The modes as the RADAR still table writes them (data/build_still_manifest.py MODES keys), and one short one.
        pd.DataFrame({"png_path": self.stills, "mode": ["CW", "PW_TDI", "mm"]}).to_parquet(self.kept)

    def write_manifest(self, name, rows):
        path = os.path.join(self.root, name)
        with open(path, "w") as f:
            f.writelines(f"{r} 0\n" for r in rows)
        return path

    def args(self, out="conditioning_v1", stills=True, views=None):
        a = [x for m in self.manifests for x in ("--manifest", m)]
        a += ["--views", views or self.views, "--acquisition", self.acq, "--out", os.path.join(self.root, out)]
        return a + (["--stills-kept", self.kept] if stills else [])

    def read(self, out="conditioning_v1"):
        return pd.read_csv(os.path.join(self.root, out, rcond.OUTPUT), dtype=str, keep_default_na=False)

    def test_every_row_gets_a_view_and_an_acquisition(self):
        info = rcond.main(self.args())
        table = self.read().set_index("path")
        self.assertEqual(list(table.index), self.videos + self.stills)
        self.assertEqual(table.loc[self.videos, "view"].tolist(), ["PSAX", "PSAX_AV", "PSAX", "OTHER", "unknown"])
        self.assertEqual(table.loc[self.videos, "source_view"].tolist(), ["PSAX_MID", "PSAX_AV", "RVOT", "OTHER", ""])
        # Effective categories: an unvalidated vendor's B-mode is unknown, as for the B-mode arm and the probes.
        self.assertEqual(table.loc[self.videos, "acquisition"].tolist(),
                         ["bmode", "unknown", "color_flow", "spectral_doppler", "unknown"])
        self.assertEqual(table.loc[self.stills, "view"].tolist(), ["unknown"] * 3)
        self.assertEqual(table.loc[self.stills, "acquisition"].tolist(), ["spectral_doppler", "spectral_doppler",
                                                                          "mmode"])
        self.assertEqual(table.kind.tolist(), ["video"] * 5 + ["still"] * 3)
        self.assertEqual([(m["rows"], m["view_known"], m["acquisition_known"], m["stills"])
                          for m in info["counts"]["manifests"]], [(3, 3, 2, 0), (2, 1, 1, 0), (3, 0, 3, 3)])
        with open(os.path.join(self.root, "conditioning_v1", "MANIFEST.json")) as f:
            manifest = json.load(f)
        self.assertEqual(manifest["vocabulary"]["version"], cc.VERSION)
        self.assertEqual(manifest["outputs"][rcond.OUTPUT]["rows"], 8)
        # The trainer's reader and loader take it.
        ids, summary = cc.label_samples(self.videos + self.stills, [3, 2, 3],
                                        os.path.join(self.root, "conditioning_v1", rcond.OUTPUT))
        self.assertEqual(ids[0].tolist(), [cc.VIEWS.index("PSAX"), cc.ACQUISITIONS.index("bmode"), 0])
        self.assertEqual([m["labelled"] for m in summary["manifests"]], [3, 2, 3])

    def test_every_still_mode_of_the_still_table_is_mapped(self):
        from build_still_manifest import MODES

        for raw, short in MODES.items():
            self.assertIn(raw.lower(), rcond.STILL_MODES)
            self.assertEqual(rcond.STILL_MODES[raw.lower()], rcond.STILL_MODES[short])

    def test_without_still_modes_the_stills_manifest_stops_the_build_unless_allowed(self):
        with self.assertRaisesRegex(SystemExit, r"Manifests \[2\] have no known view .* or no known acquisition"):
            rcond.main(self.args(stills=False))
        self.assertFalse(os.path.exists(os.path.join(self.root, "conditioning_v1")))
        info = rcond.main(self.args(stills=False) + ["--allow-unknown-manifests"])
        self.assertEqual(self.read().acquisition.tolist()[5:], ["unknown"] * 3)
        self.assertEqual(info["counts"]["allowed_unknown_manifests"], [2])

    def test_label_sources_with_other_paths_stop_the_build(self):
        # The view and acquisition tables name the clips with another root: every row stays unknown.
        moved = os.path.join(self.root, "moved_views.parquet")
        pd.read_parquet(self.views).assign(video_path=lambda d: "/other" + d.video_path).to_parquet(moved)
        with self.assertRaisesRegex(SystemExit, r"Manifests \[0, 1\] have no known view"):
            rcond.main(self.args(out="moved", views=moved))

    def test_names_outside_the_vocabulary_stop_the_build(self):
        other = os.path.join(self.root, "other_views.csv")
        pd.DataFrame({"video_path": self.videos, "view": ["A4C", "a4c", "LVOT", "A4C", "A4C"]}).to_csv(other,
                                                                                                    index=False)
        with self.assertRaisesRegex(SystemExit, r"View names .*: LVOT \(1\), a4c \(1\)"):
            rcond.main(self.args(out="bad", views=other))
        self.assertFalse(os.path.exists(os.path.join(self.root, "bad")))

    def test_never_overwrites_and_never_writes_in_the_repository(self):
        rcond.main(self.args())
        with self.assertRaisesRegex(SystemExit, "exists"):
            rcond.main(self.args())
        args = self.args()
        args[args.index("--out") + 1] = os.path.join(REPO_ROOT, "conditioning_out")
        with self.assertRaisesRegex(SystemExit, "inside the code repository"):
            rcond.main(args)


if __name__ == "__main__":
    unittest.main()
