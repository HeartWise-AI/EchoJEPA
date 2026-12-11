# tests/experiments/test_nb3_structures.py

"""experiments/nb3_structures: colour decoding, blob cleaning, Dice/HD95 and the biplane area-length EF, on synthetic
arrays (no API call, no CAMUS file)."""

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "experiments", "nb3_structures"))
import common as C  # noqa: E402
import score_pilot as S  # noqa: E402
import structures_v2 as V  # noqa: E402


class Decode(unittest.TestCase):
    def test_nearest_palette_colour_and_background(self):
        rgb = np.zeros((4, 4, 3), np.uint8)
        rgb[0, 0] = (250, 5, 5)          # near LV red
        rgb[1, 1] = (3, 2, 250)          # near LA blue
        rgb[2, 2] = (10, 10, 10)         # near black: background
        rgb[3, 3] = (128, 128, 128)      # grey: no palette colour
        lab, unmatched = C.decode(rgb)
        self.assertEqual(lab[0, 0], list(C.PALETTE).index("left_ventricle"))
        self.assertEqual(lab[1, 1], list(C.PALETTE).index("left_atrium"))
        self.assertEqual(lab[2, 2], -1)
        self.assertEqual(lab[3, 3], -1)
        self.assertAlmostEqual(unmatched, 1 / 3)

    def test_small_blobs_are_dropped(self):
        lab = np.full((100, 100), -1)
        lab[:30, :30] = 0                # 900 px: kept
        lab[50:52, 50:52] = 3            # 4 px: anti-aliasing speck
        out = S.clean_labels(lab)
        self.assertEqual((out == 0).sum(), 900)
        self.assertEqual((out == 3).sum(), 0)

    def test_thin_blend_lines_are_dropped(self):
        lab = np.full((100, 400), -1)
        lab[10:12, :] = 13               # 2 px x 400 px line (800 px): a colour-blend edge, not a structure
        lab[40:48, :] = 5                # 8 px thick band (valve-like): kept
        out = S.clean_labels(lab)
        self.assertEqual((out == 13).sum(), 0)
        self.assertEqual((out == 5).sum(), 8 * 400)


class Metrics(unittest.TestCase):
    def test_dice_and_hd95(self):
        a = np.zeros((50, 50), bool)
        a[10:20, 10:20] = True
        self.assertEqual(S.dice(a, a), 1.0)
        self.assertEqual(S.hd95(a, a), 0.0)
        b = np.roll(a, 5, axis=1)
        self.assertAlmostEqual(S.dice(a, b), 0.5)
        self.assertGreater(S.hd95(a, b), 0)

    def test_biplane_area_length_ef(self):
        # identical ellipse shrunk by 20% in each axis: volume scales by 0.8^3, EF = 1 - 0.512
        yy, xx = np.mgrid[:400, :400]
        ed = ((yy - 200) / 150) ** 2 + ((xx - 200) / 60) ** 2 <= 1
        es = ((yy - 200) / 120) ** 2 + ((xx - 200) / 48) ** 2 <= 1
        (a_ed, l_ed), (a_es, l_es) = S.area_length(ed), S.area_length(es)
        v_ed, v_es = S.biplane_volume(a_ed, l_ed, a_ed, l_ed), S.biplane_volume(a_es, l_es, a_es, l_es)
        self.assertAlmostEqual(1 - v_es / v_ed, 1 - 0.8 ** 3, places=2)


class Prompts(unittest.TestCase):
    def test_view_conditioned_prompt_lists_only_the_view_structures(self):
        p = C.prompt("A2C", C.VIEW_STRUCTURES["A2C"])
        self.assertIn("left atrial cavity", p)
        self.assertNotIn("right ventricular", p)
        self.assertIn("RGB(255, 0, 0)", p)


class PhaseTwoStructures(unittest.TestCase):
    def test_every_structure_has_a_colour_and_a_name(self):
        for view, structures in V.VIEW_STRUCTURES.items():
            self.assertIn(view, V.VIEW_NAME)
            for s in structures:
                self.assertIn(s, V.PALETTE, (view, s))
                self.assertIn(s, V.NAMES, (view, s))

    def test_colours_are_far_apart_and_not_black(self):
        cols = np.array(list(V.PALETTE.values()), float)
        d = np.linalg.norm(cols[:, None] - cols[None], axis=-1) + np.eye(len(cols)) * 1e9
        self.assertGreaterEqual(d.min(), V.MIN_COLOUR_DIST)
        self.assertTrue((np.linalg.norm(cols, axis=-1) >= 100).all())

    def test_pilot_palette_is_unchanged_prefix(self):
        self.assertEqual(list(V.PALETTE)[: len(C.PALETTE)], list(C.PALETTE))

    def test_decode_round_trip(self):
        names = list(V.PALETTE)
        rgb = np.array([[V.PALETTE[s] for s in names]], np.uint8)
        lab, unmatched = V.decode(rgb)
        self.assertEqual(lab[0].tolist(), list(range(len(names))))
        self.assertEqual(unmatched, 0)

    def test_routing_v2_structures_are_covered(self):
        import yaml
        routing = yaml.safe_load(open(os.path.join(HERE, "configs", "radar", "radar_routing_v2.yaml")))
        radar = {"lv": "left_ventricle", "rv": "right_ventricle", "la": "left_atrium", "ra": "right_atrium",
                 "mitral": "mitral_valve", "aortic": "aortic_valve", "tricuspid": "tricuspid_valve",
                 "pulmonic": "pulmonic_valve", "ivc": "inferior_vena_cava", "pericardium": "pericardium"}
        drawn = set(sum(V.VIEW_STRUCTURES.values(), []))
        for s in routing["structures"]:
            if s["name"] in radar:
                self.assertIn(radar[s["name"]], drawn, s["name"])
        self.assertTrue({"aortic_root", "ascending_aorta", "aortic_arch", "descending_aorta"} <= drawn)  # RADAR "aorta"

    def test_prompt_mentions_view_and_each_colour(self):
        p = V.prompt("PSAX_AV")
        self.assertIn("aortic valve level", p)
        for s in V.VIEW_STRUCTURES["PSAX_AV"]:
            self.assertIn(f"RGB{V.PALETTE[s]}", p)


if __name__ == "__main__":
    unittest.main()
