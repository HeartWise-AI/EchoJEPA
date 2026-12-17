# tests/data/test_still_regions.py

"""`data/still_regions.py` on synthetic regions, frames and DICOM files (no patient data): the acquisition class of
each region layout (M-mode from the spatial format, not from the Doppler trace types; tissue Doppler from the
velocity range of the main segment), spectral strips stored as several side-by-side regions (slivers dropped, the
widest segment's crop and calibration used), the frame split of multi-frame objects, and the header scan end to end
(output refused inside the repository)."""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO, "data") not in sys.path:
    sys.path.append(os.path.join(REPO, "data"))
import still_regions as sr  # noqa: E402

R = sr.Region
CMS = sr.UNITS_CM_PER_S
CM = 3


def tissue(x0=375, y0=0, x1=639, y1=204):
    return R(1, 1, x0, y0, x1, y1, 0.09, CM)


def colour(x0=375, y0=0, x1=639, y1=204):
    return R(2, 1, x0, y0, x1, y1, 0.09, CM)


def spectral(t, x0=50, x1=913, y0=212, y1=671, dy=0.8, units=CMS, ref=500):
    return R(t, 3, x0, y0, x1, y1, dy, units, ref)


class AcquisitionClassTest(unittest.TestCase):
    def test_spectral_types(self):
        self.assertEqual(sr.acquisition_class([colour(), spectral(4)]), "CW")
        self.assertEqual(sr.acquisition_class([tissue(), spectral(3, dy=0.43)]), "PW")      # ~197 cm/s range
        self.assertEqual(sr.acquisition_class([tissue(), spectral(3, dy=0.065)]), "TDI")    # ~30 cm/s range
        self.assertEqual(sr.acquisition_class([tissue(), spectral(3, units=0)]), "PW_TDI")
        self.assertEqual(sr.acquisition_class([tissue(), tissue(), spectral(0)]), "SPECTRAL_UNKNOWN")
        self.assertEqual(sr.acquisition_class([spectral(4, x1=400), spectral(3, x0=420)]), "SPECTRAL_MIXED")
        self.assertEqual(sr.acquisition_class([spectral(4)]), "CW")

    def test_tdi_threshold_is_configurable(self):
        regions = [tissue(), spectral(3, dy=0.1)]   # ~46 cm/s
        self.assertEqual(sr.acquisition_class(regions), "PW")
        self.assertEqual(sr.acquisition_class(regions, tdi_max_cms=50), "TDI")

    def test_mmode_from_spatial_format(self):
        self.assertEqual(sr.acquisition_class([tissue(), R(1, 2, 50, 213, 913, 668, 0.04, CM)]), "MMODE")
        self.assertEqual(sr.acquisition_class([tissue(), R(2, 2, 50, 213, 913, 668, 0.04, CM)]), "COLOUR_MMODE")

    def test_doppler_trace_types_are_not_mmode(self):
        # Data types 5-8 are Doppler traces (waveform format 4): a B-mode image with one stays B-mode.
        for t in (5, 6, 7, 8):
            self.assertEqual(sr.acquisition_class([tissue(), R(t, 4, 0, 600, 900, 700)]), "BMODE_2D")

    def test_two_d_and_empty(self):
        self.assertEqual(sr.acquisition_class([tissue(), colour()]), "COLOUR_2D")
        self.assertEqual(sr.acquisition_class([tissue(), R(10, 4, 0, 600, 900, 700)]), "BMODE_2D")   # with ECG
        self.assertEqual(sr.acquisition_class([]), "NO_REGIONS")
        self.assertEqual(sr.acquisition_class([R(13, 5, 0, 0, 10, 10)]), "OTHER")


class SegmentTest(unittest.TestCase):
    def test_sliver_dropped_and_widest_is_main(self):
        regions = [tissue(), spectral(3, 50, 52, dy=0.43), spectral(3, 56, 331, dy=0.43),
                   spectral(3, 334, 844, dy=0.43)]
        segs = sr.spectral_segments(regions)
        self.assertEqual([s["width"] for s in segs], [2, 275, 510])
        self.assertEqual([s["keep"] for s in segs], [False, True, True])
        self.assertEqual({s["band"] for s in segs}, {0})
        main = sr.main_segment(segs)
        self.assertEqual((main["x0"], main["x1"]), (334, 844))

    def test_main_segment_calibration_and_class(self):
        # A narrow first piece at another scale: the crop, the scale and the TDI test all come from the wide piece.
        regions = [colour(), spectral(3, 50, 154, dy=0.9), spectral(3, 173, 914, dy=0.06)]
        row = sr.describe(regions)
        self.assertEqual((row["spec_x0"], row["spec_x1"]), (173, 914))
        self.assertAlmostEqual(row["spec_dy"], 0.06)
        self.assertEqual(row["acq_class"], "TDI")
        self.assertEqual((row["n_spec_segments"], row["n_spec_kept"], row["first_segment_width"]), (2, 2, 104))

    def test_share_rule(self):
        regions = [spectral(4, 0, 70), spectral(4, 75, 1000)]   # 70 px >= min_width but < 10% of the band
        self.assertEqual([s["keep"] for s in sr.spectral_segments(regions)], [False, True])
        self.assertEqual([s["keep"] for s in sr.spectral_segments(regions, min_share=0.05)], [True, True])

    def test_stacked_strips_are_separate_bands(self):
        regions = [spectral(3, 0, 500, 100, 300), spectral(4, 0, 500, 320, 600)]
        segs = sr.spectral_segments(regions)
        self.assertEqual([(s["band"], s["index"]) for s in segs], [(0, 0), (1, 0)])
        self.assertEqual(sr.describe(regions)["n_spec_bands"], 2)

    def test_no_kept_segment(self):
        row = sr.describe([spectral(4, 0, 10)])
        self.assertIsNone(row["spec_x0"])
        self.assertEqual(row["acq_class"], "CW")
        self.assertIsNone(sr.main_segment([]))

    def test_describe_non_spectral(self):
        row = sr.describe([tissue()])
        self.assertEqual((row["acq_class"], row["n_spec_segments"], row["pairs"]), ("BMODE_2D", 0, "1/1"))
        self.assertEqual(json.loads(row["segments"]), [])


def frames(images, repeats):
    return np.concatenate([np.repeat(im[None], k, axis=0) for im, k in zip(images, repeats)])


class FramePlanTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.images = [rng.integers(0, 255, (40, 60), dtype=np.uint8) for _ in range(3)]

    def test_single(self):
        self.assertEqual(sr.frame_plan(sr.frame_changes(self.images[0][None])), ("single", [0]))

    def test_repeated_still(self):
        f = frames(self.images[:1], [6]).astype(np.int16)
        f[2, 0, 0] += 50                                # one pixel of noise is not a change
        self.assertEqual(sr.frame_plan(sr.frame_changes(f)), ("repeated_still", [5]))

    def test_concatenated_stills(self):
        f = frames(self.images, [4, 3, 5])
        self.assertEqual(sr.frame_plan(sr.frame_changes(f)), ("concatenated_stills", [3, 6, 11]))

    def test_every_frame_different(self):
        f = frames(self.images, [1, 1, 1])
        self.assertEqual(sr.frame_plan(sr.frame_changes(f)), ("concatenated_stills", [0, 1, 2]))

    def test_scrolling_loop(self):
        base = np.zeros((40, 200), np.uint8)
        f = []
        for i in range(10):                             # a sweep drawn 10 columns per frame
            base = base.copy()
            base[:, i * 10:(i + 1) * 10] = 200
            f.append(base)
        self.assertEqual(sr.frame_plan(sr.frame_changes(np.stack(f))), ("loop", []))

    def test_colour_frames(self):
        f = np.repeat(frames(self.images, [2, 2])[..., None], 3, axis=-1)
        self.assertEqual(sr.frame_plan(sr.frame_changes(f)), ("concatenated_stills", [1, 3]))


def write_dicom(path, regions, n_frames=1, pixels=None):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.6.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    items = []
    for r in regions:
        it = Dataset()
        it.RegionDataType, it.RegionSpatialFormat = r.data_type, r.spatial_format
        it.RegionLocationMinX0, it.RegionLocationMinY0 = r.x0, r.y0
        it.RegionLocationMaxX1, it.RegionLocationMaxY1 = r.x1, r.y1
        it.PhysicalDeltaY, it.PhysicalUnitsYDirection, it.ReferencePixelY0 = r.delta_y, r.units_y, r.ref_y0
        items.append(it)
    broken = Dataset()
    broken.RegionDataType = 3                           # no format or box: skipped
    ds.SequenceOfUltrasoundRegions = items + [broken]
    if pixels is not None:
        n_frames, rows, cols = pixels.shape
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = rows, cols, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
        ds.PixelData = pixels.astype(np.uint8).tobytes()
    ds.NumberOfFrames = n_frames
    ds.save_as(path, enforce_file_format=True)


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_regions_from_file(self):
        import pydicom
        p = os.path.join(self.dir, "a.dcm")
        write_dicom(p, [colour(), spectral(4, 50, 63), spectral(4, 81, 893)])
        regions = sr.regions_from_dataset(pydicom.dcmread(p, stop_before_pixels=True))
        self.assertEqual(len(regions), 3)
        row = sr.scan_file(p)
        self.assertEqual((row["acq_class"], row["n_spec_segments"], row["spec_x0"], row["error"]), ("CW", 2, 81, None))

    def test_unreadable_file(self):
        p = os.path.join(self.dir, "bad.dcm")
        with open(p, "wb") as f:
            f.write(b"not a dicom")
        row = sr.scan_file(p)
        self.assertIsNone(row["acq_class"])
        self.assertTrue(row["error"])

    def test_main_end_to_end(self):
        rng = np.random.default_rng(1)
        ims = [rng.integers(0, 255, (16, 24), dtype=np.uint8) for _ in range(2)]
        paths = {"s1": [colour(), spectral(3, dy=0.43)], "s2": [tissue(), R(1, 2, 50, 213, 913, 668, 0.04, CM)],
                 "s3": []}
        rows = []
        for key, regions in paths.items():
            p = os.path.join(self.dir, f"{key}.dcm")
            write_dicom(p, regions)
            rows.append({"still_id": key, "dcm_path": p})
        p = os.path.join(self.dir, "s4.dcm")
        write_dicom(p, [tissue(), spectral(4)], pixels=frames(ims, [3, 2]))
        rows.append({"still_id": "s4", "dcm_path": p})
        table = os.path.join(self.dir, "paths.csv")
        pd.DataFrame(rows).to_csv(table, index=False)
        out = os.path.join(self.dir, "out.parquet")
        sr.main(["--paths", table, "--key", "still_id", "--out", out, "--threads", "2", "--frame-plans"])
        got = pd.read_parquet(out).set_index("still_id")
        self.assertEqual(got.acq_class.to_dict(), {"s1": "PW", "s2": "MMODE", "s3": "NO_REGIONS", "s4": "CW"})
        self.assertNotIn("dcm_path", got.columns)
        self.assertEqual((got.loc["s4", "n_frames"], got.loc["s4", "frame_plan"]), (5, "concatenated_stills"))
        self.assertEqual(json.loads(got.loc["s4", "frames_kept"]), [2, 4])
        self.assertTrue(pd.isna(got.loc["s1", "frame_plan"]))

    def test_output_inside_repo_refused(self):
        table = os.path.join(self.dir, "paths.csv")
        pd.DataFrame({"still_id": [], "dcm_path": []}).to_csv(table, index=False)
        with self.assertRaises(SystemExit):
            sr.main(["--paths", table, "--key", "still_id", "--out", os.path.join(REPO, "x.parquet")])


if __name__ == "__main__":
    unittest.main()
