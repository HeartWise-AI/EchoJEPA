# tests/data/test_view_relabel.py

"""view_relabel.py on synthetic tables: the quotas, which clips may be drawn, one clip per patient, what the screen
leaves, and the upload folder `prepare` writes."""

import contextlib
import io
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import radar_pilot as rp
import view_relabel as vl
from tools.labelbox.pilot_upload import VIEW_RELABEL, read_plan

CLASSES = ["A2C", "A2C_LV", "A2C_ZOOM", "A3C", "A3C_LV", "A3C_ZOOM", "A4C", "A4C_LV", "A4C_ZOOM", "A5C", "A5C_ZOOM",
           "OTHER", "PLAX", "PLAX_DEEP", "PLAX_ZOOM", "PSAX", "PSAX_AV", "RVINF", "SUBCOSTAL", "SUPRASTERNAL"]


def manifest(rows):
    """Clips as the manifest has them; each row may override a default."""
    base = dict(split="train", view="A4C", acq_category="bmode", acq_confidence="header", acq_vendor_validated=True,
                n_frames=40, vendor="GE Vingmed Ultrasound", model="E95", dicom_path="d", video_path=None,
                patient_id=None, study_id=None)
    out = []
    for i, row in enumerate(rows):
        clip = {**base, "patient_id": f"p{i}", "study_id": f"s{i}", "video_path": f"/a/b/{i}/clip{i}.mp4", **row}
        out.append(clip)
    return pd.DataFrame(out)


class TestQuotas(unittest.TestCase):
    def test_the_set_is_400_psax_200_plax_zoom_and_400_spread_evenly(self):
        q = vl.quotas(CLASSES)
        self.assertEqual((q["PSAX"], q["PLAX_ZOOM"], sum(q.values())), (400, 200, 1000))
        others = [n for view, n in q.items() if view not in vl.UPSAMPLED]
        self.assertEqual(len(others), 18)
        self.assertLessEqual(max(others) - min(others), 1)

    def test_a_missing_upsampled_class_stops(self):
        with self.assertRaisesRegex(SystemExit, "PLAX_ZOOM"):
            vl.quotas([c for c in CLASSES if c != "PLAX_ZOOM"])


class TestQuotasFile(unittest.TestCase):
    def read(self, listed):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "quotas.json")
            Path(path).write_text(json.dumps(listed))
            return vl.quotas_from(path, CLASSES, vl.clip_screen.Inputs(vl.__file__))

    def test_a_later_batch_gives_its_own_quotas_and_leaves_out_zeros(self):
        self.assertEqual(self.read({"PSAX": 400, "SUBCOSTAL": 100, "A2C": 0}), {"PSAX": 400, "SUBCOSTAL": 100})

    def test_a_view_the_manifest_lacks_stops(self):
        with self.assertRaisesRegex(SystemExit, "A4C_RV"):
            self.read({"PSAX": 10, "A4C_RV": 10})  # an option added in Labelbox is no predicted class.

    def test_counts_are_whole_numbers(self):
        for bad in ({"PSAX": 1.5}, {"PSAX": -1}, {"PSAX": True}, {"PSAX": "10"}, [], {}):
            with self.assertRaises(SystemExit):
                self.read(bad)

    def test_the_first_batch_has_no_batch_number(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            vl.main(["prepare", "--out-dir", "d", "--flags", "f", "--out", "o", "--batch-number", "1"])


class TestEligible(unittest.TestCase):
    def kept(self, rows, patients=(), tails=()):
        return list(vl.eligible_clips(manifest(rows), set(patients), set(tails)).patient_id)

    def test_color_doppler_and_other_stay(self):
        self.assertEqual(self.kept([{"acq_category": "color_flow"}, {"view": "OTHER"}]), ["p0", "p1"])

    def test_only_the_train_split(self):
        self.assertEqual(self.kept([{"split": "test"}, {"split": "val"}, {}]), ["p2"])

    def test_a_held_out_draw_may_take_the_validation_split_but_never_test(self):
        rows = manifest([{"split": "test"}, {"split": "val"}, {}])
        self.assertEqual(list(vl.eligible_clips(rows, set(), set(), splits=("val",)).patient_id), ["p1"])
        for bad in (("test",), ("val", "test"), ()):
            with self.assertRaisesRegex(SystemExit, "split"):
                vl.eligible_clips(rows, set(), set(), splits=bad)

    def test_no_still_no_unknown_mode_and_no_clip_without_a_view(self):
        self.assertEqual(self.kept([{"n_frames": 3}, {"acq_category": "unknown"}, {"view": None}, {}]), ["p3"])

    def test_no_listed_patient_or_clip(self):
        self.assertEqual(self.kept([{}, {}, {}], patients=["p0"], tails=["b/1/clip1"]), ["p2"])

    def test_a_listed_clip_matches_whatever_root_and_extension_the_list_has(self):
        tails = set(vl.path_tail(pd.Series(["/other/root/a/b/7/clip7.avi"])))
        self.assertEqual(tails, set(vl.path_tail(pd.Series(["/a/b/7/clip7.mp4"]))))


class TestDraw(unittest.TestCase):
    def test_one_clip_per_patient_over_all_views(self):
        rows = [{"view": v, "patient_id": f"p{i}"} for i in range(6) for v in ("PSAX", "A2C_ZOOM")]
        drawn = vl.draw_clips(manifest(rows), {"PSAX": 3, "A2C_ZOOM": 3}, seed=1)
        self.assertEqual(len(drawn), 6)
        self.assertTrue(drawn.patient_id.is_unique)

    def test_the_rarest_view_chooses_first(self):
        rows = ([{"view": "A2C_ZOOM", "patient_id": "shared"}]
                + [{"view": "PSAX", "patient_id": "shared"}] + [{"view": "PSAX"} for _ in range(5)])
        drawn = vl.draw_clips(manifest(rows), {"PSAX": 6, "A2C_ZOOM": 1}, seed=1)
        self.assertEqual(drawn[drawn.view == "A2C_ZOOM"].patient_id.tolist(), ["shared"])

    def test_the_same_seed_draws_the_same_clips(self):
        clips = manifest([{"view": "PSAX"} for _ in range(30)])
        one, two = (vl.draw_clips(clips, {"PSAX": 5}, seed=7).video_path.tolist() for _ in range(2))
        self.assertEqual(one, two)
        self.assertNotEqual(one, vl.draw_clips(clips, {"PSAX": 5}, seed=8).video_path.tolist())

    def test_reference_clips_are_other_patients_of_the_drawn_layouts_and_never_other(self):
        clips = manifest([{"patient_id": "drawn"}, {}, {"view": "OTHER"}, {"model": "elsewhere"}])
        reference = vl.reference_clips(clips, clips.iloc[:1], per_layout=5, seed=1)
        self.assertEqual(reference.patient_id.tolist(), ["p1"])


class TestKeys(unittest.TestCase):
    def test_the_keys_are_the_uploaders_and_say_nothing_of_the_path(self):
        key = vl.global_key(b"secret", "/a/b/clip.mp4")
        self.assertTrue(VIEW_RELABEL.global_key.fullmatch(key))
        self.assertTrue(VIEW_RELABEL.study_key.fullmatch(vl.set_key(b"secret")))
        self.assertNotIn("clip", key)


def screened(rows):
    base = dict(view="A4C", decision="keep", vendor="GE Vingmed Ultrasound", dicom_image_content="0001",
                acq_category="bmode")
    return pd.DataFrame([{**base, **row} for row in rows])


class TestPick(unittest.TestCase):
    def test_only_what_the_screen_keeps_in_drawn_order(self):
        clips = screened([{"decision": "exclude", "video_path": "a"}, {"decision": "uncertain", "video_path": "b"},
                          {"video_path": "c"}, {"video_path": "d"}])
        self.assertEqual(vl.pick_clips(clips, {"A4C": 1}).video_path.tolist(), ["c"])

    def test_no_ge_3d_or_multi_panel_code(self):
        clips = screened([{"dicom_image_content": "0041", "video_path": "a"}, {"video_path": "b"}])
        self.assertEqual(vl.pick_clips(clips, {"A4C": 1}).video_path.tolist(), ["b"])

    def test_color_doppler_is_kept(self):
        clips = screened([{"acq_category": "color_flow", "video_path": "a"}])
        self.assertEqual(len(vl.pick_clips(clips, {"A4C": 1})), 1)

    def test_a_view_short_of_its_quota_stops(self):
        with self.assertRaisesRegex(SystemExit, r"A4C.*1 of 2"):
            vl.pick_clips(screened([{"video_path": "a"}]), {"A4C": 2})


class TestPrepare(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = self.root / "set"
        self.dir.mkdir(mode=0o700)
        (self.dir / rp.SECRET_NAME).write_text("secret")
        views = ["PSAX", "PLAX_ZOOM", "A4C"]
        clips = manifest([{"view": v, "form": "view_review", "mode_source": "header",
                           "global_key": vl.global_key(b"secret", f"/a/b/{i}/clip{i}.mp4")}
                          for i, v in enumerate(views)])
        clips[list(rp.CLIP_COLUMNS)].to_csv(self.dir / "shortlist_clips.csv", index=False)
        flags = clips[["video_path"]].assign(decision="keep", decision_reasons="", pixel_mode="bmode")
        for column in rp.MEDIA_COLUMNS:
            flags[column] = "x"
        flags["dicom_image_content"] = "0001"
        self.flags = self.dir / "flags.parquet"
        flags.astype(str).to_parquet(self.flags)
        self.write_info({"date": "2026-10-30"})
        (self.dir / vl.RECORD).write_text(json.dumps({"quotas": {v: 1 for v in views}}))

    def write_info(self, calibration):
        Path(str(self.flags) + ".info.json").write_text(json.dumps({"calibration": calibration}))

    def run_prepare(self, changed=(), batch_number=None, shuffle=False, no_prefill=False):
        def encode(_ffmpeg, _source, target):
            Path(target).write_bytes(b"video " + target.encode())

        args = mock.Mock(out_dir=str(self.dir), flags=str(self.flags), out=self.root / "upload", ffmpeg="ffmpeg",
                         batch_number=batch_number, shuffle=shuffle, no_prefill=no_prefill)
        with mock.patch.object(rp, "screen_chain", return_value={}), \
                mock.patch.object(vl.clip_screen, "changed_media", return_value=list(changed)), \
                mock.patch("tools.labelbox.workflow_test.encode", encode), \
                contextlib.redirect_stdout(io.StringIO()):
            vl.prepare(args)
        return args.out

    def test_the_folder_passes_the_uploaders_checks_in_one_batch(self):
        plan = read_plan(self.run_prepare())
        self.assertEqual(plan.kind, VIEW_RELABEL)
        self.assertEqual(sorted(plan.views.values()), ["A4C", "PLAX_ZOOM", "PSAX"])
        self.assertEqual(len(plan.rows), 3)
        self.assertEqual(len(plan.batches("view_review")), 1)

    def test_no_path_or_identifier_reaches_the_upload_folder(self):
        out = self.run_prepare()
        text = "".join(p.read_text() for p in (out / "items").iterdir()) + (out / vl.PREPARE_RECORD).read_text()
        self.assertFalse(re.search(r"/a/b/|\bp[0-9]\b|\bs[0-9]\b", text))

    def test_a_private_list_maps_the_keys_to_the_clips(self):
        self.run_prepare()
        picked = pd.read_csv(self.dir / vl.PICKED, dtype=str)
        self.assertEqual(len(picked), 3)
        self.assertEqual(os.stat(self.dir / vl.PICKED).st_mode & 0o077, 0)

    def test_a_provisional_screen_is_refused(self):
        self.write_info(None)
        with self.assertRaisesRegex(SystemExit, "provisional"):
            self.run_prepare()
        self.assertFalse((self.root / "upload").exists())

    def test_a_clip_changed_since_the_screen_stops(self):
        with self.assertRaisesRegex(SystemExit, "no longer hold"):
            self.run_prepare(changed=["key"])
        self.assertFalse((self.root / "upload").exists())

    def test_a_first_batch_is_named_as_before_and_keeps_the_drawn_order(self):
        plan = read_plan(self.run_prepare())
        self.assertIsNone(plan.batch)
        self.assertEqual(plan.predictions_name, VIEW_RELABEL.predictions_name)
        self.assertEqual(list(plan.views.values()), ["PSAX", "PLAX_ZOOM", "A4C"])

    def test_a_later_batch_carries_its_number_to_the_uploader(self):
        out = self.run_prepare(batch_number=2)
        plan = read_plan(out)
        self.assertEqual(plan.batch, 2)
        name, = plan.batches("view_review")
        self.assertTrue(name.startswith(f"{VIEW_RELABEL.batch_prefix} 2 "))
        self.assertEqual(json.loads((out / vl.PREPARE_RECORD).read_text())["batch_number"], 2)

    def test_shuffle_mixes_the_views_with_the_draws_seed(self):
        drawn = [vl.global_key(b"secret", f"/a/b/{i}/clip{i}.mp4") for i in range(12)]
        clips = manifest([{"form": "view_review", "mode_source": "header", "global_key": key} for key in drawn])
        clips[list(rp.CLIP_COLUMNS)].to_csv(self.dir / "shortlist_clips.csv", index=False)
        flags = clips[["video_path"]].assign(decision="keep", decision_reasons="", pixel_mode="bmode")
        for column in rp.MEDIA_COLUMNS:
            flags[column] = "x"
        flags["dicom_image_content"] = "0001"
        flags.astype(str).to_parquet(self.flags)
        (self.dir / vl.RECORD).write_text(json.dumps({"quotas": {"A4C": 12}, "seed": 5}))

        order = list(read_plan(self.run_prepare(shuffle=True)).views)

        self.assertEqual(sorted(order), sorted(drawn))
        self.assertNotEqual(order, drawn)
        self.assertEqual(pd.read_csv(self.dir / vl.PICKED, dtype=str).global_key.tolist(), order)
        shutil.rmtree(self.root / "upload")
        self.assertEqual(list(read_plan(self.run_prepare(shuffle=True)).views), order)  # the same seed, the same order

    def test_a_used_folder_is_refused(self):
        (self.root / "upload").mkdir()
        (self.root / "upload" / "file").write_text("x")
        with self.assertRaisesRegex(SystemExit, "new or empty"):
            self.run_prepare()

    def test_no_prefill_sends_no_view_and_keeps_the_predicted_view_private(self):
        plan = read_plan(self.run_prepare(no_prefill=True))
        self.assertEqual(set(plan.views.values()), {""})
        self.assertIsNone(plan.prelabel_form())
        self.assertEqual(plan.prelabel_items(), [])
        picked = pd.read_csv(self.dir / vl.PICKED, dtype=str)
        self.assertEqual(sorted(picked.view), ["A4C", "PLAX_ZOOM", "PSAX"])
        self.assertFalse(json.loads((self.root / "upload" / vl.PREPARE_RECORD).read_text())["prefill"])

    def test_a_stratified_draw_keeps_each_strata_quota(self):
        keys = [vl.global_key(b"secret", f"/a/b/{i}/clip{i}.mp4") for i in range(3)]
        pd.DataFrame({"global_key": keys, "stratum": ["S1", "S2", "S1"]}).to_csv(self.dir / vl.STRATA, index=False)
        (self.dir / vl.RECORD).write_text(json.dumps({"quotas": {"S1": 1, "S2": 1}, "by": "stratum"}))
        plan = read_plan(self.run_prepare())
        self.assertEqual(list(plan.views), [keys[0], keys[1]])  # the first of S1 in drawn order, then S2
        strata = pd.read_csv(self.dir / "picked_strata.csv", dtype=str)
        self.assertEqual(strata.stratum.tolist(), ["S1", "S2"])
        self.assertEqual(json.loads((self.root / "upload" / vl.PREPARE_RECORD).read_text())["strata"],
                         {"S1": 1, "S2": 1})

    def test_a_drawn_clip_without_a_stratum_stops(self):
        pd.DataFrame({"global_key": ["radar-view-" + "0" * 24], "stratum": ["S1"]}).to_csv(self.dir / vl.STRATA,
                                                                                             index=False)
        (self.dir / vl.RECORD).write_text(json.dumps({"quotas": {"S1": 1}, "by": "stratum"}))
        with self.assertRaisesRegex(SystemExit, f"{vl.STRATA} lacks a stratum for some drawn clips"):
            self.run_prepare()

    def test_no_strata_file_of_an_earlier_prepare_stays_behind(self):
        (self.dir / vl.PICKED_STRATA).write_text("global_key,stratum\nold,S1\n")
        self.run_prepare()
        self.assertFalse((self.dir / vl.PICKED_STRATA).exists())

    def test_a_folder_in_use_is_refused_and_a_finished_prepare_leaves_no_lock(self):
        (self.dir / vl.LOCK).write_text("1\n")
        with self.assertRaisesRegex(SystemExit, "Another draw or prepare is using --out-dir"):
            self.run_prepare()
        self.assertFalse((self.root / "upload").exists())
        (self.dir / vl.LOCK).unlink()
        self.run_prepare()
        self.assertFalse((self.dir / vl.LOCK).exists())


class TestStrataDraw(unittest.TestCase):
    """`draw --strata` on a synthetic manifest: only listed clips, quotas by stratum, the record's denominators."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        rows = ([{"view": "OTHER"} for _ in range(8)] + [{"view": "A4C"} for _ in range(8)]
                + [{"view": "PSAX", "split": "test"} for _ in range(4)])
        self.clips = manifest(rows)
        self.clips.to_parquet(self.root / "videos.parquet")
        strata = pd.DataFrame({"video_path": self.clips.video_path,
                               "stratum": ["S1"] * 8 + ["S2"] * 6 + [None, None] + ["S1"] * 4})
        self.strata = self.root / "strata.parquet"
        strata.dropna().to_parquet(self.strata)
        (self.root / "quotas.json").write_text(json.dumps({"S1": 2, "S2": 3}))

    def run_draw(self, *extra):
        out = self.root / "draw"
        with contextlib.redirect_stdout(io.StringIO()):
            vl.main(["draw", "--videos", str(self.root / "videos.parquet"), "--out-dir", str(out), "--seed", "3",
                     "--quotas", str(self.root / "quotas.json"), "--strata", str(self.strata), "--oversample", "1",
                     "--min-draw", "0", *extra])
        return out

    def test_only_listed_train_clips_by_stratum(self):
        out = self.run_draw()
        drawn = pd.read_csv(out / "shortlist_clips.csv", dtype=str)
        strata = pd.read_csv(out / vl.STRATA, dtype=str)
        self.assertEqual(strata.global_key.tolist(), drawn.global_key.tolist())
        self.assertEqual(strata.stratum.value_counts().to_dict(), {"S2": 3, "S1": 2})
        listed = set(self.clips.video_path[:14])
        self.assertTrue(set(drawn.video_path) <= listed)  # never an unlisted or a test-split clip
        record = json.loads((out / vl.RECORD).read_text())
        self.assertEqual(record["by"], "stratum")
        self.assertEqual(record["eligible"], {"S1": {"clips": 8, "patients": 8}, "S2": {"clips": 6, "patients": 6}})
        self.assertEqual(record["eligible_patients"], {"all": 14, "in_several_strata": 0})
        self.assertFalse((out / vl.LOCK).exists())

    def test_a_patient_in_several_strata_is_drawn_once_and_counted(self):
        self.clips.loc[self.clips.index[8:14], "patient_id"] = [f"p{i}" for i in range(6)]  # S2's patients are S1's
        self.clips.to_parquet(self.root / "videos.parquet")
        out = self.run_draw()
        drawn = pd.read_csv(out / "shortlist_clips.csv", dtype=str)
        self.assertTrue(drawn.patient_id.is_unique)
        record = json.loads((out / vl.RECORD).read_text())
        self.assertEqual(record["eligible"]["S2"], {"clips": 6, "patients": 6})
        self.assertEqual(record["eligible_patients"], {"all": 8, "in_several_strata": 6})

    def test_numeric_strata_match_the_quotas_keys(self):
        strata = pd.read_parquet(self.strata)
        strata["stratum"] = strata.stratum.map({"S1": 1, "S2": 2})
        strata.to_parquet(self.strata)
        (self.root / "quotas.json").write_text(json.dumps({"1": 2, "2": 3}))
        out = self.run_draw()
        self.assertEqual(pd.read_csv(out / vl.STRATA, dtype=str).stratum.value_counts().to_dict(), {"2": 3, "1": 2})

    def test_a_stratum_a_spreadsheet_would_run_as_a_formula_is_refused(self):
        for bad in ("=1+1", "+S1", "-S1", "@S1"):
            pd.DataFrame({"video_path": self.clips.video_path[:2], "stratum": [bad, "S2"]}).to_parquet(self.strata)
            with self.subTest(stratum=bad), self.assertRaisesRegex(SystemExit, "formula"):
                self.run_draw()

    def test_a_draw_clears_the_strata_of_an_earlier_prepare(self):
        out = self.root / "draw"
        out.mkdir(mode=0o700)
        (out / vl.PICKED_STRATA).write_text("global_key,stratum\nold,S1\n")
        self.run_draw()
        self.assertFalse((out / vl.PICKED_STRATA).exists())

    def test_a_second_draw_into_a_folder_in_use_is_refused(self):
        out = self.root / "draw"
        out.mkdir(mode=0o700)
        (out / vl.LOCK).write_text("1\n")
        with self.assertRaisesRegex(SystemExit, "Another draw or prepare is using --out-dir"):
            self.run_draw()
        self.assertEqual(sorted(p.name for p in out.iterdir()), [vl.LOCK])  # nothing written, the lock left as found

    def test_a_validation_split_draw_records_its_split(self):
        self.clips.loc[self.clips.index[:8], "split"] = "val"
        self.clips.to_parquet(self.root / "videos.parquet")
        (self.root / "quotas.json").write_text(json.dumps({"S1": 2}))
        out = self.run_draw("--splits", "val")
        drawn = pd.read_csv(out / "shortlist_clips.csv", dtype=str)
        self.assertTrue(set(drawn.video_path) <= set(self.clips.video_path[:8]))
        self.assertEqual(json.loads((out / vl.RECORD).read_text())["splits"], ["val"])

    def test_the_test_split_is_refused_on_the_command_line(self):
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(stderr):
            self.run_draw("--splits", "test")
        self.assertEqual(stop.exception.code, 2)  # argparse's refusal, not a later stop of the draw
        self.assertIn("argument --splits: invalid choice: 'test'", stderr.getvalue())
        self.assertFalse((self.root / "draw").exists())

    def test_a_draw_takes_one_split(self):
        stderr = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(stderr):
            self.run_draw("--splits", "train", "val")
        self.assertIn("one split", stderr.getvalue())
        self.assertFalse((self.root / "draw").exists())

    def test_strata_need_quotas_by_stratum(self):
        (self.root / "quotas.json").write_text(json.dumps({"A4C": 2}))
        unknown = re.escape("--quotas names views the manifest has no clips of: ['A4C']")
        with self.assertRaisesRegex(SystemExit, unknown):
            self.run_draw()

    def test_a_clip_listed_twice_stops(self):
        pd.DataFrame({"video_path": [self.clips.video_path[0]] * 2, "stratum": ["S1", "S2"]}).to_parquet(self.strata)
        with self.assertRaisesRegex(SystemExit, "once"):
            self.run_draw()


if __name__ == "__main__":
    unittest.main()
