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


if __name__ == "__main__":
    unittest.main()
