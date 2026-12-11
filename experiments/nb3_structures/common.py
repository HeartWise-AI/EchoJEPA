# experiments/nb3_structures/common.py

"""Nano Banana 3 (gemini-nano-banana-3) pilot: cardiac structures of the RADAR ontology on public CAMUS frames.

Shared by run_pilot.py and score_pilot.py: CAMUS frame selection, the fixed structure palette, the view-conditioned
prompts and the colour decoder. Public data only; no MHI or other patient images go to the API (Robert, 2026-12-11).

Data: CAMUS (Leclerc et al., IEEE TMI 2019, doi:10.1109/TMI.2019.2900516), CC BY-NC-SA 4.0, non-commercial research.
"""

import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

CAMUS = "/media/data1/datasets/external_echo/CREATIS/CAMUS_public/CAMUS_public"
OUT = os.environ.get("NB3_OUT", "/volume/EchoJEPA/artifacts/radar/nb3_pilot_20261211")
ONTOLOGY = "configs/radar/radar-caption-ontology-v2.yaml"  # view classes and structure ids (main, 2026-12-11)

# One fixed RGB colour per structure (ontology ids; "lv_myocardium" is the CAMUS class, not an ontology structure).
PALETTE = {
    "left_ventricle": (255, 0, 0),
    "lv_myocardium": (0, 255, 0),
    "left_atrium": (0, 0, 255),
    "right_ventricle": (255, 255, 0),
    "right_atrium": (255, 0, 255),
    "mitral_valve": (0, 255, 255),
    "tricuspid_valve": (255, 128, 0),
    "interatrial_septum": (128, 0, 255),
    "interventricular_septum": (128, 255, 0),
    "aortic_valve": (255, 128, 128),
    "left_ventricular_outflow_tract": (128, 128, 255),
    "aortic_root": (0, 128, 255),
    "right_ventricular_outflow_tract": (255, 0, 128),
    "pericardium": (128, 64, 0),
}
NAMES = {
    "left_ventricle": "left ventricular cavity (blood pool inside the endocardial border, papillary muscles and trabeculations included)",
    "lv_myocardium": "left ventricular myocardium (the wall between the endocardial and epicardial borders)",
    "left_atrium": "left atrial cavity",
    "right_ventricle": "right ventricular cavity",
    "right_atrium": "right atrial cavity",
    "mitral_valve": "mitral valve leaflets",
    "tricuspid_valve": "tricuspid valve leaflets",
    "interatrial_septum": "interatrial septum",
}
# Arm A label sets: what the standard view shows, from the ontology v2 view descriptions.
#   A2C: "Left ventricle, left atrium and mitral valve seen from the apex; the right heart is excluded."
#   A4C: "All four chambers seen from the apex, with the mitral and tricuspid valves and the interatrial septum."
VIEW_STRUCTURES = {
    "A2C": ["left_ventricle", "left_atrium", "mitral_valve"],
    "A4C": ["left_ventricle", "left_atrium", "right_ventricle", "right_atrium", "mitral_valve", "tricuspid_valve", "interatrial_septum"],
}
VIEW_NAME = {"A2C": "apical 2-chamber", "A4C": "apical 4-chamber"}
CAMUS3 = ["left_ventricle", "lv_myocardium", "left_atrium"]  # CAMUS mask labels 1, 2, 3
GT_LABEL = {"left_ventricle": 1, "lv_myocardium": 2, "left_atrium": 3}


def prompt(view, structures):
    legend = "; ".join(f"{NAMES[s]} = RGB{PALETTE[s]}" for s in structures)
    return (f"This is one frame of a transthoracic echocardiogram, {VIEW_NAME[view]} view (B-mode ultrasound). "
            "Produce a colour segmentation map of the cardiac structures, exactly the same size and alignment as the input, "
            "black (0,0,0) background, filled regions with flat colours, no shading, no outlines, no text, no legend. "
            f"Use exactly these colours: {legend}. "
            "Draw only these structures, and only where they are visible in this frame; leave everything else black, "
            "including the area outside the ultrasound sector.")


def view_of(cam):  # 2CH -> A2C
    return {"2CH": "A2C", "4CH": "A4C"}[cam]


def read(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(path))  # (H, W) or (T, H, W), apex at the top


def spacing_mm(path):
    sx, sy = sitk.ReadImage(path).GetSpacing()[:2]
    return float(sy), float(sx)


def cfg(patient, cam):
    out = {}
    for line in open(f"{CAMUS}/database_nifti/{patient}/Info_{cam}.cfg"):
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def frames_table(split="testing", extra=2):
    """One row per selected frame: ED and ES (expert masks) plus `extra` evenly spaced frames between them (CAMUS
    semi-automatic masks), for every patient of the official CAMUS split and both views."""
    patients = [p.strip() for p in open(f"{CAMUS}/database_split/subgroup_{split}.txt") if p.strip()]
    rows = []
    for p in patients:
        for cam in ("2CH", "4CH"):
            seq = f"{CAMUS}/database_nifti/{p}/{p}_{cam}_half_sequence.nii.gz"
            n = read(seq).shape[0]
            ed_img, es_img = read(f"{CAMUS}/database_nifti/{p}/{p}_{cam}_ED.nii.gz"), read(f"{CAMUS}/database_nifti/{p}/{p}_{cam}_ES.nii.gz")
            s = read(seq)
            ed = next(i for i in range(n) if np.array_equal(s[i], ed_img))
            es = next(i for i in range(n) if np.array_equal(s[i], es_img))
            between = [int(round(ed + (es - ed) * k / (extra + 1))) for k in range(1, extra + 1)]
            c = cfg(p, cam)
            for kind, idx in [("ED", ed), ("ES", es)] + [(f"mid{k + 1}", i) for k, i in enumerate(between)]:
                rows.append(dict(patient=p, cam=cam, view=view_of(cam), kind=kind, index=idx, ed=ed, es=es, n_frames=n,
                                 ef_cfg=float(c["EF"]), quality=c.get("ImageQuality"), frame_id=f"{p}_{cam}_{kind}"))
    return pd.DataFrame(rows)


def frame_and_mask(row):
    """uint8 image (H, W) and integer mask (H, W): the expert single-frame files at ED/ES, the sequence otherwise."""
    base = f"{CAMUS}/database_nifti/{row['patient']}/{row['patient']}_{row['cam']}"
    if row["kind"] in ("ED", "ES"):
        img, gt = read(f"{base}_{row['kind']}.nii.gz"), read(f"{base}_{row['kind']}_gt.nii.gz")
    else:
        img, gt = read(f"{base}_half_sequence.nii.gz")[row["index"]], read(f"{base}_half_sequence_gt.nii.gz")[row["index"]]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), np.rint(gt).astype(np.uint8)


def colour_mask(gt, structures=CAMUS3):
    out = np.zeros(gt.shape + (3,), np.uint8)
    for s in structures:
        out[gt == GT_LABEL[s]] = PALETTE[s]
    return out


def decode(rgb, max_dist=90):
    """Nearest palette colour per pixel; -1 for black/background or colours far from every palette entry.
    Returns (label map with indices into list(PALETTE)), fraction of non-black pixels that matched no palette colour)."""
    x = rgb.astype(np.int32)
    cols = np.array(list(PALETTE.values()), np.int32)
    dist = np.linalg.norm(x[..., None, :] - cols[None, None], axis=-1)
    black = np.linalg.norm(x, axis=-1) < 60
    lab = np.where((dist.min(-1) < max_dist) & ~black, dist.argmin(-1), -1)
    nonblack = ~black
    unmatched = float(((dist.min(-1) >= max_dist) & nonblack).sum() / max(nonblack.sum(), 1))
    return lab, unmatched


def sector_mask(img):
    """The ultrasound fan: non-zero pixels, closed and hole-filled."""
    from scipy import ndimage as ndi
    m = ndi.binary_closing(img > 2, iterations=5)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m
