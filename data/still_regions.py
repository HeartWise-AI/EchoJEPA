# data/still_regions.py

"""A Doppler still's acquisition class and spectral segments, read from its DICOM ultrasound regions, and the frame
split of a multi-frame spectral object. Header only, except `frame_plan`, which reads pixels in memory and writes
none.

Acquisition class (`acquisition_class`), from `SequenceOfUltrasoundRegions` (RegionDataType `t`, RegionSpatialFormat
`f`; DICOM PS3.3 C.8.5.5.1):

- a spectral region (`f` = 3): `CW` (`t` = 4), `PW` or `TDI` (`t` = 3; `TDI` when the full velocity range of the main
  segment is below `tdi_max_cms`: tissue Doppler is recorded at a few cm/s, blood flow at tens to hundreds), `PW_TDI`
  (`t` = 3 with no velocity calibration), `SPECTRAL_UNKNOWN` (`t` = 0: some systems store the strip with no data type),
  `SPECTRAL_MIXED` (CW and PW segments in one image);
- otherwise an M-mode region (`f` = 2): `COLOUR_MMODE` (colour flow, `t` = 2) or `MMODE`;
- otherwise a 2D region (`f` = 1): `COLOUR_2D` (`t` = 2) or `BMODE_2D`;
- `NO_REGIONS` (no region sequence: mostly secondary captures), `OTHER` (anything else).

The M-mode test uses the spatial format: the data types 5-8 are Doppler traces (mean, mode, max, volume), not M-mode.

Spectral segments (`spectral_segments`). The spectral strip of one image can be stored as several regions side by side
on the same rows: a sweep frozen across a restart or a scale change is written as pieces, each with its own
calibration, and the first piece is often a sliver a few pixels wide. Regions whose rows overlap by at least
`band_overlap` form one band; each region of a band is a segment, kept when it is at least `min_width` pixels and
`min_share` of the band's width. `main_segment` is the widest kept segment: the crop and the velocity scale of a
still come from it, not from the first region. Every kept segment can be its own still (same image, its own crop and
calibration); the measurement panel and the targets stay with the main segment.

Frame split (`frame_plan`) of a multi-frame spectral or M-mode object, from the share of pixels that change between
consecutive frames (`frame_changes`): `single` (one frame), `repeated_still` (every step static: one image stored as
many frames; keep the last), `concatenated_stills` (static runs separated by jumps: several images; keep the last
frame of each run), `loop` (a live, scrolling recording; no frame is a still, so none is kept).

Command line (header scan; the table it writes holds the input's key column and the classes, never a path, unless the
key is one; the output must be outside this repository):

    python data/still_regions.py --paths <table with dcm_path> --key still_id --out <dir>/still_regions.parquet
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

T_NONE, T_TISSUE, T_COLOR, T_PW, T_CW = 0, 1, 2, 3, 4
F_2D, F_MMODE, F_SPECTRAL = 1, 2, 3
UNITS_CM_PER_S = 7

CLASSES = ("CW", "PW", "TDI", "PW_TDI", "SPECTRAL_UNKNOWN", "SPECTRAL_MIXED", "MMODE", "COLOUR_MMODE", "COLOUR_2D",
           "BMODE_2D", "NO_REGIONS", "OTHER")
SPECTRAL_CLASSES = frozenset(CLASSES[:6])
PLANS = ("single", "repeated_still", "concatenated_stills", "loop")

TDI_MAX_CMS = 35.0
MIN_WIDTH = 64
MIN_SHARE = 0.1
BAND_OVERLAP = 0.5


@dataclass(frozen=True)
class Region:
    data_type: int
    spatial_format: int
    x0: int
    y0: int
    x1: int
    y1: int
    delta_y: float = 0.0
    units_y: int = 0
    ref_y0: int = 0

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def velocity_range_cms(self):
        """Full velocity range of a spectral region in cm/s; None without a cm/s calibration."""
        if self.units_y != UNITS_CM_PER_S or not self.delta_y:
            return None
        return abs(float(self.delta_y)) * (self.y1 - self.y0)


def regions_from_dataset(ds):
    """The regions of a pydicom dataset (header only); an item missing a type, format or box is skipped."""
    out = []
    for r in getattr(ds, "SequenceOfUltrasoundRegions", None) or []:
        try:
            out.append(Region(int(r.RegionDataType), int(r.RegionSpatialFormat), int(r.RegionLocationMinX0),
                              int(r.RegionLocationMinY0), int(r.RegionLocationMaxX1), int(r.RegionLocationMaxY1),
                              float(getattr(r, "PhysicalDeltaY", 0) or 0),
                              int(getattr(r, "PhysicalUnitsYDirection", 0) or 0),
                              int(getattr(r, "ReferencePixelY0", 0) or 0)))
        except (AttributeError, TypeError, ValueError):
            continue
    return out


def _overlap(a, b):
    """Shared rows of two regions as a share of the shorter one."""
    inter = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(0, inter) / max(1, min(a.y1 - a.y0, b.y1 - b.y0))


def spectral_segments(regions, min_width=MIN_WIDTH, min_share=MIN_SHARE, band_overlap=BAND_OVERLAP):
    """Spectral regions as segments: dicts with the region's fields, `band` (index of the strip, top to bottom),
    `index` (left to right within the band), `width` and `keep`."""
    spec = sorted((r for r in regions if r.spatial_format == F_SPECTRAL), key=lambda r: (r.y0, r.x0))
    bands = []
    for r in spec:
        for band in bands:
            if all(_overlap(r, o) >= band_overlap for o in band):
                band.append(r)
                break
        else:
            bands.append([r])
    out = []
    for b, band in enumerate(sorted(bands, key=lambda band: min(r.y0 for r in band))):
        total = max(r.x1 for r in band) - min(r.x0 for r in band)
        for i, r in enumerate(sorted(band, key=lambda r: r.x0)):
            keep = r.width >= min_width and r.width >= min_share * max(1, total)
            out.append({**asdict(r), "band": b, "index": i, "width": r.width, "keep": bool(keep)})
    return out


def segment_region(segment):
    """The `Region` of a segment dict."""
    return Region(**{k: segment[k] for k in Region.__dataclass_fields__})


def main_segment(segments):
    """The widest kept segment (the leftmost of equals); None when none is kept."""
    kept = [s for s in segments if s["keep"]]
    if not kept:
        return None
    return max(kept, key=lambda s: (s["width"], -s["x0"]))


def acquisition_class(regions, tdi_max_cms=TDI_MAX_CMS, **segment_kw):
    """One of `CLASSES` for a still's regions (see the module docstring)."""
    if not regions:
        return "NO_REGIONS"
    spectral = [r for r in regions if r.spatial_format == F_SPECTRAL]
    if spectral:
        types = {r.data_type for r in spectral}
        if {T_CW, T_PW} <= types:
            return "SPECTRAL_MIXED"
        if T_CW in types:
            return "CW"
        if T_PW in types:
            seg = main_segment(spectral_segments([r for r in spectral if r.data_type == T_PW], **segment_kw))
            ref = segment_region(seg) if seg else max(spectral, key=lambda r: r.width)
            vr = ref.velocity_range_cms
            if vr is None:
                return "PW_TDI"
            return "TDI" if vr < tdi_max_cms else "PW"
        return "SPECTRAL_UNKNOWN"
    pairs = {(r.data_type, r.spatial_format) for r in regions}
    if any(f == F_MMODE for _, f in pairs):
        return "COLOUR_MMODE" if (T_COLOR, F_MMODE) in pairs else "MMODE"
    if (T_COLOR, F_2D) in pairs:
        return "COLOUR_2D"
    if (T_TISSUE, F_2D) in pairs:
        return "BMODE_2D"
    return "OTHER"


def describe(regions, n_frames=1, **kw):
    """One row of the scan table: class, frame count, segments, and the main segment's crop and calibration in the
    still table's column names (`spec_x0..spec_y1`, `spec_dy`, `spec_ref_y0`)."""
    seg_kw = {k: kw[k] for k in ("min_width", "min_share", "band_overlap") if k in kw}
    segs = spectral_segments(regions, **seg_kw)
    main = main_segment(segs)
    row = {"acq_class": acquisition_class(regions, kw.get("tdi_max_cms", TDI_MAX_CMS), **seg_kw),
           "n_frames": int(n_frames), "n_regions": len(regions), "n_spec_segments": len(segs),
           "n_spec_kept": sum(s["keep"] for s in segs), "n_spec_bands": len({s["band"] for s in segs}),
           "first_segment_width": segs[0]["width"] if segs else None,
           "pairs": ";".join(f"{r.data_type}/{r.spatial_format}" for r in regions),
           "segments": json.dumps([{k: s[k] for k in ("band", "index", "data_type", "x0", "y0", "x1", "y1", "delta_y",
                                                      "units_y", "ref_y0", "keep")} for s in segs])}
    for k, src in (("spec_x0", "x0"), ("spec_y0", "y0"), ("spec_x1", "x1"), ("spec_y1", "y1"), ("spec_dy", "delta_y"),
                   ("spec_ref_y0", "ref_y0"), ("spec_data_type", "data_type")):
        row[k] = main[src] if main else None
    row["spec_velocity_range_cms"] = segment_region(main).velocity_range_cms if main else None
    return row


def frame_changes(frames, pixel_threshold=20):
    """Share of pixels whose grey level moves by more than `pixel_threshold` between consecutive frames
    (frames: N x H x W or N x H x W x C)."""
    a = np.asarray(frames)
    if a.ndim == 4:
        a = a.astype(np.float32).mean(axis=-1)
    a = a.astype(np.int16)
    if len(a) < 2:
        return np.zeros(0)
    return (np.abs(np.diff(a, axis=0)) > pixel_threshold).reshape(len(a) - 1, -1).mean(axis=1)


def frame_plan(changes, static_max=0.002, jump_min=0.2, static_share=0.95):
    """(kind, frame indices to keep) from `frame_changes` (length n_frames - 1); kinds in `PLANS`."""
    c = np.asarray(changes, dtype=float)
    n = len(c) + 1
    if n == 1:
        return "single", [0]
    jumps = np.flatnonzero(c >= jump_min)
    rest = np.delete(c, jumps)
    if rest.size and (rest <= static_max).mean() < static_share:
        return "loop", []
    if not jumps.size:
        return "repeated_still", [n - 1]
    ends = [int(j) for j in jumps] + [n - 1]   # step j goes from frame j to j + 1: frame j ends a run
    return "concatenated_stills", ends


def scan_file(path, **kw):
    """`describe` of one DICOM, header only; an unreadable file gives `acq_class` = None and `error`."""
    import pydicom
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as e:  # noqa: BLE001 (any unreadable file is recorded, not raised)
        return {"acq_class": None, "error": type(e).__name__}
    return {**describe(regions_from_dataset(ds), int(getattr(ds, "NumberOfFrames", 1) or 1), **kw), "error": None}


def plan_file(path, **kw):
    """`frame_plan` of one multi-frame DICOM: pixels decoded in memory, never written."""
    import pydicom
    ds = pydicom.dcmread(path)
    kind, keep = frame_plan(frame_changes(ds.pixel_array), **kw)
    return {"frame_plan": kind, "frames_kept": json.dumps(keep)}


def ensure_outside_repo(path):
    repo = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    target = os.path.realpath(path)
    if os.path.commonpath([repo, target]) == repo:
        raise SystemExit(f"--out {path} is inside the code repository: write scan tables outside it.")


def read_table(path, columns):
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paths", required=True, help="CSV or parquet with a `dcm_path` column and the key column.")
    p.add_argument("--key", required=True, help="Column copied to the output to join back (e.g. still_id).")
    p.add_argument("--out", required=True, help="Output parquet; must be outside this repository.")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--limit", type=int, help="Scan a random sample of this many rows (seed 0).")
    p.add_argument("--frame-plans", action="store_true", help="Decode multi-frame spectral/M-mode files in memory "
                                                              "and add `frame_plan`, `frames_kept`.")
    p.add_argument("--tdi-max-cms", type=float, default=TDI_MAX_CMS)
    p.add_argument("--min-width", type=int, default=MIN_WIDTH)
    p.add_argument("--min-share", type=float, default=MIN_SHARE)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    ensure_outside_repo(a.out)
    t = read_table(a.paths, ["dcm_path", a.key] if a.key != "dcm_path" else ["dcm_path"])
    if a.limit:
        t = t.sample(min(a.limit, len(t)), random_state=0)
    kw = {"tdi_max_cms": a.tdi_max_cms, "min_width": a.min_width, "min_share": a.min_share}
    with ThreadPoolExecutor(a.threads) as ex:
        rows = list(ex.map(lambda p: scan_file(p, **kw), t.dcm_path))
    out = pd.concat([t[[a.key]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    if a.frame_plans:
        moving = SPECTRAL_CLASSES | {"MMODE", "COLOUR_MMODE"}
        multi = out.index[(out.n_frames.fillna(1) > 1) & out.acq_class.isin(moving)]
        plans = {i: plan_file(t.dcm_path.iloc[i]) for i in multi}
        out["frame_plan"] = [plans.get(i, {}).get("frame_plan") for i in out.index]
        out["frames_kept"] = [plans.get(i, {}).get("frames_kept") for i in out.index]
    out.to_parquet(a.out, index=False)
    print(json.dumps({"rows": len(out), "acq_class": out.acq_class.fillna("ERROR").value_counts().to_dict(),
                      "multi_segment": int((out.n_spec_segments.fillna(0) > 1).sum()),
                      "first_segment_narrow": int((out.first_segment_width.fillna(1e9) < a.min_width).sum())},
                     indent=1))


if __name__ == "__main__":
    sys.exit(main())
