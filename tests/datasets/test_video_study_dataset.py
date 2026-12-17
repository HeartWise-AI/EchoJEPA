# tests/datasets/test_video_study_dataset.py

"""`VideoStudyDataset`: a long manifest grouped into studies, a random bag of a study's videos at
every training read and a fixed one in evaluation, padded slots masked, failed videos padded,
and study-level targets checked."""

import hashlib
import os
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from src.datasets.video_study_dataset import VideoStudyDataset, group_studies, read_split

FRAMES, SIZE = 4, 32


def write_video(path, frames=12, fps=8):
    import cv2

    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE, SIZE))
    for i in range(frames):
        writer.write(np.full((SIZE, SIZE, 3), (40 + 10 * i) % 256, np.uint8))
    writer.release()


class TestVideoStudyDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = tmp.name
        rows = []
        # Study s0: 4 videos (2 A4C, 2 A2C); s1: 1 video; s2: 2 videos, one unreadable.
        plan = {"s0": [("A4C", True)] * 2 + [("A2C", True)] * 2, "s1": [("A4C", True)],
                "s2": [("A4C", True), ("A4C", False)]}
        targets = {"s0": (60.0, "normal"), "s1": (35.0, "abnormal"), "s2": (np.nan, "normal")}
        for study, videos in plan.items():
            for v, (view, readable) in enumerate(videos):
                path = os.path.join(cls.tmp, study, f"{v}.mp4")
                if readable:
                    write_video(path)
                else:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "wb") as f:
                        f.write(b"not a video")
                rows.append({"video_path": path, "study_id": study, "patient_id": f"p-{study}", "view": view, "split": "train",
                             "lvef": targets[study][0], "lv_dysfunction": targets[study][1]})
        cls.table = pd.DataFrame(rows)

    def dataset(self, training, **kwargs):
        options = dict(target_columns=["lvef", "lv_dysfunction"], labels_map={"lv_dysfunction": {"normal": 0, "abnormal": 1}},
                       num_videos=3, shuffle_videos=True, training=training, frames_per_clip=FRAMES, frame_step=1,
                       num_clips_per_video=2)
        options.update(kwargs)
        return VideoStudyDataset(self.table, **options)

    def test_studies_are_grouped_with_study_level_targets(self):
        ds = self.dataset(training=False)
        self.assertEqual(ds.study_ids, ["s0", "s1", "s2"])
        np.testing.assert_array_equal(ds.targets[:, 1], [0.0, 1.0, 0.0])
        self.assertEqual(ds.targets[0, 0], 60.0)
        self.assertTrue(np.isnan(ds.targets[2, 0]))

    def test_item_shapes_and_padding(self):
        ds = self.dataset(training=False)
        clips, targets, mask, indices, views = ds[1]  # s1 has one video for three slots.
        self.assertEqual(tuple(clips.shape), (3 * 2, 3, FRAMES, SIZE, SIZE))
        self.assertEqual(mask.tolist(), [True, False, False])
        self.assertEqual(tuple(indices.shape), (6, FRAMES))
        self.assertTrue((indices[2:] == -1).all())
        self.assertTrue((clips[2:] == 0).all())
        self.assertEqual(targets.tolist(), [35.0, 1.0])
        self.assertEqual(views.tolist(), [-1, -1, -1])

    def test_evaluation_reads_the_first_videos_in_path_order_every_time(self):
        ds = self.dataset(training=False, num_videos=2, sampling_mode="fixed")
        self.assertEqual(ds.selection, "fixed")
        for _ in range(3):
            self.assertEqual(ds.select(ds.studies[0][1]), [0, 1])
        a, b = ds[0], ds[0]
        torch.testing.assert_close(a[0], b[0])

    def test_training_draws_another_bag_of_the_study(self):
        ds = self.dataset(training=True, num_videos=2)
        self.assertEqual(ds.selection, "random")
        random.seed(0)
        bags = {tuple(ds.select(ds.studies[0][1])) for _ in range(30)}
        self.assertGreater(len(bags), 1)
        self.assertTrue(all(len(b) == 2 and len(set(b)) == 2 and set(b) <= {0, 1, 2, 3} for b in bags))
        ds_fixed = self.dataset(training=True, num_videos=2, shuffle_videos=False)
        self.assertEqual(ds_fixed.selection, "fixed")

    def test_a_failed_video_pads_its_slot_and_a_failed_study_is_none(self):
        ds = self.dataset(training=False)
        clips, _, mask, _, _ = ds[2]
        self.assertEqual(mask.tolist(), [True, False, False])
        broken = self.table[self.table.video_path.str.endswith("s2/1.mp4")]
        with self.assertRaisesRegex(ValueError, "enough videos"):
            VideoStudyDataset(broken, target_columns=["lvef"], num_videos=1, frames_per_clip=FRAMES, frame_step=1,
                              min_videos=2)
        ds_broken = VideoStudyDataset(broken, target_columns=["lvef"], num_videos=1, frames_per_clip=FRAMES,
                                      frame_step=1)
        self.assertIsNone(ds_broken.get_item_study(0))
        with self.assertRaisesRegex(RuntimeError, "could not be read"):
            ds_broken[0]

    def test_view_filter_and_min_videos(self):
        ds = self.dataset(training=False, view_column="view", views=["A2C"])
        self.assertEqual(ds.study_ids, ["s0"])
        self.assertEqual(len(ds.studies[0][1]), 2)
        ds = self.dataset(training=False, min_videos=2)
        self.assertEqual(ds.study_ids, ["s0", "s2"])

    def test_disagreeing_study_targets_and_unmapped_labels_are_refused(self):
        table = self.table.copy()
        table.loc[table.study_id == "s0", "lvef"] = [60.0, 61.0, 60.0, 60.0]
        with self.assertRaisesRegex(ValueError, "different values"):
            group_studies(table, "video_path", "study_id", ["lvef"])
        with self.assertRaisesRegex(ValueError, "labels_map"):
            group_studies(self.table, "video_path", "study_id", ["lv_dysfunction"])
        with self.assertRaisesRegex(ValueError, "missing from"):
            group_studies(self.table, "video_path", "study_id", ["lv_dysfunction"],
                          labels_map={"lv_dysfunction": {"normal": 0}})
        with self.assertRaisesRegex(ValueError, "no `missing` column"):
            group_studies(self.table, "video_path", "study_id", ["missing"])

    def test_a_conflict_on_a_filtered_out_video_is_still_refused(self):
        table = self.table.copy()
        a2c = (table.study_id == "s0") & (table.view == "A2C")
        table.loc[a2c, "lvef"] = 61.0
        with self.assertRaisesRegex(ValueError, "different values"):
            group_studies(table, "video_path", "study_id", ["lvef"], view_column="view", views=["A4C"])

    def test_patient_ids_are_mandatory(self):
        with self.assertRaisesRegex(ValueError, "patient id column"):
            self.dataset(False, patient_column=None)
        with self.assertRaisesRegex(ValueError, "patient id column"):
            VideoStudyDataset(self.table.drop(columns="patient_id"), target_columns=["lvef"], frames_per_clip=FRAMES)
        table = self.table.copy()
        table.loc[0, "patient_id"] = np.nan
        with self.assertRaisesRegex(ValueError, "nonmissing patient id"):
            VideoStudyDataset(table, target_columns=["lvef"], frames_per_clip=FRAMES)

    def test_training_stops_after_bounded_retries(self):
        broken = self.table[self.table.video_path.str.endswith("s2/1.mp4")]
        ds = VideoStudyDataset(broken, target_columns=["lvef"], num_videos=1, frames_per_clip=FRAMES, frame_step=1,
                               training=True)
        with self.assertRaisesRegex(RuntimeError, "could be read"):
            ds[0]

    def test_read_split(self):
        path = os.path.join(self.tmp, "videos.csv")
        table = self.table.copy()
        table.loc[table.study_id == "s2", "split"] = "val"
        table.to_csv(path, index=False)
        self.assertEqual(sorted(read_split({"data_filename": path}, "val").study_id.unique()), ["s2"])
        with self.assertRaisesRegex(ValueError, "no row"):
            read_split({"data_filename": path}, "test")
        self.assertEqual(len(read_split({"dataset_train": path}, "train")), len(table))
        with self.assertRaisesRegex(ValueError, "dataset_test"):
            read_split({}, "test")
        # Identifier columns are read as text: patient 0123 stays 0123, not 123 (or 123.0 next to a gap).
        ids = os.path.join(self.tmp, "ids.csv")
        with open(ids, "w") as f:
            f.write("video_path,study_id,patient_id,split\na.mp4,1,0123,val\nb.mp4,2,,val\n")
        rows = read_split({"data_filename": ids}, "val")
        self.assertEqual(rows.patient_id.iloc[0], "0123")
        self.assertEqual(rows.study_id.tolist(), ["1", "2"])

    def test_view_classes_follow_the_selected_videos(self):
        view_map = {"A4C": 0, "A2C": 1}
        ds = self.dataset(training=False, view_column="view", view_labels_map=view_map)
        self.assertEqual(ds.studies[0][3], [0, 0, 1, 1])  # s0's videos in path order: 0, 1 (A4C), 2, 3 (A2C)
        _, _, mask, _, views = ds[0]
        chosen = ds.select(ds.studies[0][1], study_id="s0")
        self.assertEqual((mask.tolist(), views.tolist()), ([True, True, True], [ds.studies[0][3][i] for i in chosen]))
        _, _, mask, _, views = ds[1]
        self.assertEqual((mask.tolist(), views.tolist()), ([True, False, False], [0, -1, -1]))
        ds = self.dataset(training=True, view_column="view", view_labels_map=view_map, num_videos=2)
        random.seed(3)
        for _ in range(10):
            _, _, _, _, views = ds[0]
            self.assertTrue(set(views.tolist()) <= {0, 1})
        # Unknown views need an `Other` class; classes are numbered without gaps.
        with self.assertRaisesRegex(ValueError, "Other"):
            self.dataset(training=False, view_column="view", view_labels_map={"A4C": 0})
        ds = self.dataset(training=False, view_column="view", view_labels_map={"A4C": 0, "Other": 1})
        self.assertEqual(ds.studies[0][3], [0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "without gaps"):
            self.dataset(training=False, view_column="view", view_labels_map={"A4C": 0, "A2C": 2})
        with self.assertRaisesRegex(ValueError, "view_column"):
            self.dataset(training=False, view_labels_map=view_map)

    def test_seeded_evaluation_does_not_depend_on_global_rng_and_varies_by_bag(self):
        ds = self.dataset(training=False, num_videos=2, eval_seed=77)
        paths = ds.studies[0][1]
        self.assertEqual(ds.selection, "seeded_random")
        a = ds.select(paths, study_id="s0")
        random.seed(1234)
        for _ in range(50):
            random.random()
        self.assertEqual(ds.select(paths, study_id="s0"), a)
        bags = set()
        for index in range(20):
            ds.eval_bag_index = index
            bags.add(tuple(ds.select(paths, study_id="s0")))
        self.assertGreater(len(bags), 1)
        ds.eval_bag_index = 0
        self.assertEqual(ds.select(paths, study_id="s0"), a)

    def test_balanced_sampling_covers_rare_families_without_replacement(self):
        ds = self.dataset(training=False, num_videos=3, view_column="view", sampling_mode="view_balanced")
        paths = [f"{i}.mp4" for i in range(22)]
        families = ["A4C"] * 20 + ["PLAX", "PSAX"]
        for bag in range(20):
            ds.eval_bag_index = bag
            chosen = ds.select(paths, families, "study")
            self.assertEqual({families[i] for i in chosen}, {"A4C", "PLAX", "PSAX"})
            self.assertEqual(len(set(chosen)), 3)
            self.assertEqual(chosen, ds.select(paths, families, "study"))
        ds.num_videos = 30
        self.assertEqual(set(ds.select(paths, families, "study")), set(range(22)))
        # Missing families are never invented or duplicated.
        ds.num_videos = 4
        self.assertEqual(len(set(ds.select(paths, ["A4C"] * 22, "study"))), 4)

    def test_balanced_sampling_without_filler_families_draws_the_same_bags_as_before(self):
        def before(rng, families, size):
            # select()'s view_balanced branch as it was before filler_families existed.
            buckets = {}
            for index, family in enumerate(families):
                buckets.setdefault(family, []).append(index)
            for bucket in buckets.values():
                rng.shuffle(bucket)
            chosen = []
            while len(chosen) < min(size, len(families)):
                active = [family for family, bucket in buckets.items() if bucket]
                rng.shuffle(active)
                for family in active:
                    chosen.append(buckets[family].pop())
                    if len(chosen) == min(size, len(families)):
                        break
            rng.shuffle(chosen)
            return chosen

        import hashlib
        draw = random.Random(5)
        names = ["A4C", "A2C", "PLAX", "PSAX", "OTHER", "SUBCOSTAL"]
        for training in (False, True):
            ds = self.dataset(training=training, view_column="view", sampling_mode="view_balanced", eval_seed=3)
            for case in range(200):
                families = [draw.choice(names[:draw.randint(1, 6)]) for _ in range(draw.randint(1, 40))]
                paths = [f"{i}.mp4" for i in range(len(families))]
                ds.num_videos, ds.eval_bag_index = draw.randint(1, 15), case % 3
                if training:
                    random.seed(case)
                    got = ds.select(paths, families, f"s{case}")
                    random.seed(case)
                    want = before(random, families, ds.num_videos)
                else:
                    got = ds.select(paths, families, f"s{case}")
                    digest = hashlib.sha256(f"3:{case % 3}:s{case}".encode()).digest()
                    want = before(random.Random(int.from_bytes(digest[:8], "big")), families, ds.num_videos)
                self.assertEqual(got, want)

    def test_filler_families_only_take_slots_the_round_robin_leaves(self):
        ds = self.dataset(training=False, view_column="view", sampling_mode="view_balanced", filler_families=["A2C"])
        self.assertEqual(ds.filler_families, {"A2C"})
        families = ["A4C"] * 5 + ["PLAX"] * 2 + ["OTHER"] * 10 + ["SUBCOSTAL"] * 3
        paths = [f"{i}.mp4" for i in range(len(families))]
        ds.filler_families = frozenset({"OTHER"})
        plain = self.dataset(training=False, view_column="view", sampling_mode="view_balanced")
        for bag in range(20):
            ds.eval_bag_index = plain.eval_bag_index = bag
            for size, other in ((6, 0), (10, 0), (12, 2), (25, 10)):
                ds.num_videos = plain.num_videos = size
                chosen = ds.select(paths, families, "study")
                self.assertEqual(len(set(chosen)), min(size, len(paths)))
                self.assertEqual(sum(families[i] == "OTHER" for i in chosen), other, (bag, size))
                self.assertEqual(chosen, ds.select(paths, families, "study"))  # seeded: same bag again
            # The named families are still covered round-robin: with 6 slots, each of the 3 gets 2.
            ds.num_videos = 6
            counts = {f: sum(families[i] == f for i in ds.select(paths, families, "study")) for f in ("A4C", "PLAX")}
            self.assertEqual(counts, {"A4C": 2, "PLAX": 2})
            # Without the option, OTHER takes part in the round-robin from the first round.
            plain.num_videos = 4
            self.assertEqual(sum(families[i] == "OTHER" for i in plain.select(paths, families, "study")), 1)
        # Several filler families share the leftover slots round-robin; a study of fillers only still fills.
        ds.filler_families = frozenset({"OTHER", "X"})
        ds.num_videos = 4
        fillers = ["OTHER"] * 3 + ["X"] * 3
        chosen = ds.select(paths[:6], fillers, "study")
        self.assertEqual(len(set(chosen)), 4)
        self.assertEqual(sorted(fillers[i] for i in chosen), ["OTHER", "OTHER", "X", "X"])

    def test_filler_families_are_checked(self):
        balanced = dict(view_column="view", sampling_mode="view_balanced")
        with self.assertRaisesRegex(ValueError, "only used by sampling_mode: view_balanced"):
            self.dataset(training=False, view_column="view", sampling_mode="random", filler_families=["A2C"])
        for bad in ("A2C", [], [""], [None], ("A2C",), {"A2C": "x"}):
            with self.assertRaisesRegex(ValueError, "nonempty list"):
                self.dataset(training=False, filler_families=bad, **balanced)
        # A family no video has after view_family_map (here the map spells it `Other2`) is a spelling error.
        with self.assertRaisesRegex(ValueError, r"\['Other'\] match no video"):
            self.dataset(training=False, filler_families=["Other"], view_family_map={"A2C": "Other2"}, **balanced)
        ds = self.dataset(training=False, filler_families=["Other2"], view_family_map={"A2C": "Other2"}, **balanced)
        self.assertEqual(ds.filler_families, {"Other2"})
        # A family whose videos are all filtered out (here by `views`) can never fill a slot: refused too.
        with self.assertRaisesRegex(ValueError, r"\['A2C'\] match no video"):
            self.dataset(training=False, filler_families=["A2C"], views=["A4C"], **balanced)

    @staticmethod
    def select_before_mixed(ds, paths, families, study_id):
        """select() as it was before `sampling_mode: mixed` existed (filler_families included)."""
        rng = random
        if not ds.training:
            digest = hashlib.sha256(f"{ds.eval_seed}:{ds.eval_bag_index}:{study_id}".encode()).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
        if ds.selection in ("random", "seeded_random"):
            return rng.sample(range(len(paths)), min(ds.num_videos, len(paths)))
        if ds.selection == "view_balanced":
            buckets = {}
            for index, family in enumerate(families):
                buckets.setdefault(family, []).append(index)
            for bucket in buckets.values():
                rng.shuffle(bucket)
            size = min(ds.num_videos, len(paths))
            chosen = []
            for tier in ([f for f in buckets if f not in ds.filler_families],
                         [f for f in buckets if f in ds.filler_families]):
                while len(chosen) < size:
                    active = [family for family in tier if buckets[family]]
                    if not active:
                        break
                    rng.shuffle(active)
                    for family in active:
                        chosen.append(buckets[family].pop())
                        if len(chosen) == size:
                            break
            rng.shuffle(chosen)
            return chosen
        return list(range(min(ds.num_videos, len(paths))))

    def cases(self, count, seed=7):
        draw = random.Random(seed)
        names = ["A4C", "A2C", "PLAX", "PSAX", "OTHER", "SUBCOSTAL"]
        for case in range(count):
            families = [draw.choice(names[:draw.randint(1, 6)]) for _ in range(draw.randint(1, 40))]
            yield case, [f"{i}.mp4" for i in range(len(families))], families, draw.randint(1, 15)

    def test_without_mixed_mode_every_mode_draws_the_same_bags_as_before(self):
        settings = [dict(sampling_mode="random"), dict(sampling_mode="fixed", shuffle_videos=True),
                    dict(sampling_mode="view_balanced", view_column="view"),
                    dict(sampling_mode="view_balanced", view_column="view", filler_families=["A2C"])]
        for options, training in ((o, t) for o in settings for t in (False, True)):
            ds = self.dataset(training=training, eval_seed=1729, **options)
            if "filler_families" in options:
                ds.filler_families = frozenset({"OTHER"})
            for case, paths, families, size in self.cases(300):
                ds.num_videos, ds.eval_bag_index = size, case % 6
                random.seed(case)
                got = ds.select(paths, families, f"s{case}")
                after = random.random()  # the training stream is left where it was too
                random.seed(case)
                want = self.select_before_mixed(ds, paths, families, f"s{case}")
                self.assertEqual(got, want, (options, training, case))
                self.assertEqual(after, random.random())

    def test_mixed_evaluation_bag_k_is_bag_k_div_2_of_random_then_balanced(self):
        options = dict(view_column="view", eval_seed=1729)
        for filler in (None, ["A2C"]):
            mixed = self.dataset(training=False, sampling_mode="mixed", filler_families=filler, **options)
            plain = self.dataset(training=False, sampling_mode="random", **options)
            balanced = self.dataset(training=False, sampling_mode="view_balanced", filler_families=filler, **options)
            self.assertEqual(mixed.selection, "mixed")
            if filler:
                mixed.filler_families = balanced.filler_families = frozenset({"OTHER"})
            for case, paths, families, size in self.cases(300):
                mixed.num_videos = plain.num_videos = balanced.num_videos = size
                bags = []
                for k in range(6):
                    mixed.eval_bag_index = k
                    bags.append(mixed.select(paths, families, f"s{case}"))
                want = []
                for k in range(6):
                    source = (plain, balanced)[k % 2]
                    source.eval_bag_index = k // 2
                    want.append(source.select(paths, families, f"s{case}"))
                self.assertEqual(bags, want, (filler, case))
                # 6 mixed bags = random bags 0-2 + balanced bags 0-2 (the same clips, in the same order).
                self.assertEqual(sorted(map(tuple, bags)), sorted(map(tuple, want[0::2] + want[1::2])))

    def test_mixed_training_bags_are_random_or_balanced_by_a_seeded_coin(self):
        mixed = self.dataset(training=True, sampling_mode="mixed", view_column="view", filler_families=["A2C"])
        plain = self.dataset(training=True, sampling_mode="random", view_column="view")
        balanced = self.dataset(training=True, sampling_mode="view_balanced", view_column="view", filler_families=["A2C"])
        mixed.filler_families = balanced.filler_families = frozenset({"OTHER"})
        schemes = []
        for case, paths, families, size in self.cases(2000, seed=11):
            mixed.num_videos = plain.num_videos = balanced.num_videos = size
            random.seed(case)
            got = mixed.select(paths, families, f"s{case}")
            after = random.random()
            random.seed(case)
            source = balanced if random.random() < 0.5 else plain  # the coin, then that scheme's own draws
            self.assertEqual(got, source.select(paths, families, f"s{case}"), case)
            self.assertEqual(after, random.random())
            schemes.append(source is balanced)
            random.seed(case)  # seeded: the same bag again
            self.assertEqual(got, mixed.select(paths, families, f"s{case}"))
        self.assertTrue(0.45 < np.mean(schemes) < 0.55, np.mean(schemes))

    def test_mixed_mode_is_checked(self):
        with self.assertRaisesRegex(ValueError, "mixed sampling requires view_column"):
            self.dataset(training=False, sampling_mode="mixed")
        with self.assertRaisesRegex(ValueError, "contradicts"):
            self.dataset(training=False, sampling_mode="mixed", view_column="view", shuffle_videos=False)
        with self.assertRaisesRegex(ValueError, "match no video"):
            self.dataset(training=False, sampling_mode="mixed", view_column="view", filler_families=["OTHER"])
        for training in (False, True):
            ds = self.dataset(training=training, sampling_mode="mixed", view_column="view", filler_families=["A2C"])
            self.assertEqual((ds.selection, ds.filler_families), ("mixed", {"A2C"}))
            self.assertEqual(ds[0][2].tolist(), [True, True, True])

    def test_probability_and_type_metadata_follow_sampling_and_padding(self):
        table = self.table.copy()
        table["p4"] = np.where(table.view == "A4C", 0.8, 0.1)
        table["p2"] = 1 - table.p4
        table["kind"] = np.where(table.view == "A4C", "bmode", "color")
        ds = VideoStudyDataset(table, target_columns=["lvef"], frames_per_clip=FRAMES, num_videos=3,
                               view_column="view", view_labels_map={"A4C": 0, "A2C": 1},
                               view_probability_columns={"A2C": "p2", "A4C": "p4"},
                               acquisition_column="kind", acquisition_labels_map={"bmode": 0, "color": 1})
        item = ds[0]
        for view, probs, kind in zip(item[4], item[5]["view_probs"], item[5]["acquisition_ids"]):
            self.assertAlmostEqual(float(probs[0]), 0.8 if view == 0 else 0.1, places=6)
            self.assertEqual(int(kind), int(view))
        padded = ds[1]
        self.assertTrue((padded[5]["view_probs"][1:] == 0).all())
        self.assertEqual(padded[5]["acquisition_ids"].tolist(), [0, -1, -1])
        with self.assertRaisesRegex(ValueError, "cover every"):
            VideoStudyDataset(table, target_columns=["lvef"], view_column="view",
                              view_labels_map={"A4C": 0, "A2C": 1}, view_probability_columns={"A4C": "p4"})
