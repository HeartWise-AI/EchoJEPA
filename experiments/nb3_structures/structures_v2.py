# experiments/nb3_structures/structures_v2.py

"""Phase 2 structure set: every RADAR v2 view (configs/radar/radar_routing_v2.yaml) with the structures it shows.

Used only by a Phase 2 run (not started; it needs a passing CAMUS pilot and Robert's go). The pilot keeps
common.PALETTE / VIEW_STRUCTURES unchanged, so its prompts and decoding stay reproducible.

How the table was built:
- the RADAR v2 report structures (lv, rv, la, ra, mitral, aortic, tricuspid, pulmonic, aorta, ivc, pericardium) are
  drawn in every view whose routing lists them (strict views; weak_views left out except SUBCOSTAL for ivc);
- sub-parts that a teacher can outline and that RADAR captions use (LV myocardium, septa, LVOT, RVOT, aortic root,
  pulmonary artery, descending aorta) are added where the standard view shows them;
- RADAR "aorta" is split into aortic_root (PLAX, A3C, A5C) and ascending_aorta / aortic_arch / descending_aorta.

Public evaluation data per structure (masks): CAMUS A2C/A4C (LV, myocardium, LA); Unity Imaging (A4C RV, RA; licence
CC BY-NC-ND: check that a third-party API is allowed before sending a frame); none for valves, PSAX, PLAX,
subcostal or suprasternal views. Those are scored as agreement and by eye, not as accuracy.
"""

import numpy as np

from common import NAMES as NAMES_V1
from common import PALETTE as PALETTE_V1

# The pilot palette plus colours for the new structures; every pair stays >= MIN_COLOUR_DIST apart in RGB, so the
# nearest-colour decoder (max_dist 90 in common.decode) cannot confuse two structures.
PALETTE = dict(PALETTE_V1) | {
    "inferior_vena_cava": (0, 128, 128),
    "ascending_aorta": (0, 0, 128),
    "aortic_arch": (128, 0, 128),
    "descending_aorta": (0, 255, 128),
    "pulmonic_valve": (255, 255, 255),
    "pulmonary_artery": (0, 128, 0),
    "coronary_sinus": (255, 255, 128),
}
MIN_COLOUR_DIST = 100

NAMES = dict(NAMES_V1) | {
    "interventricular_septum": "interventricular septum (the muscular wall between the two ventricles)",
    "aortic_valve": "aortic valve leaflets",
    "left_ventricular_outflow_tract": "left ventricular outflow tract (below the aortic valve)",
    "aortic_root": "aortic root (sinuses of Valsalva up to the sinotubular junction)",
    "right_ventricular_outflow_tract": "right ventricular outflow tract (below the pulmonic valve)",
    "pericardium": "pericardium (the bright line around the heart) and any pericardial fluid",
    "inferior_vena_cava": "inferior vena cava lumen",
    "ascending_aorta": "ascending aorta lumen",
    "aortic_arch": "aortic arch lumen",
    "descending_aorta": "descending thoracic aorta lumen (circle or tube behind the left atrium or below the arch)",
    "pulmonic_valve": "pulmonic valve leaflets",
    "pulmonary_artery": "main pulmonary artery lumen",
    "coronary_sinus": "coronary sinus",
}

VIEW_NAME = {
    "A2C": "apical 2-chamber", "A3C": "apical 3-chamber (apical long axis)", "A4C": "apical 4-chamber",
    "A5C": "apical 5-chamber", "PLAX": "parasternal long axis", "PSAX": "parasternal short axis, mid-papillary level",
    "PSAX_AV": "parasternal short axis, aortic valve level", "RVINF": "right ventricular inflow",
    "SUBCOSTAL": "subcostal 4-chamber", "SUBCOSTAL_IVC": "subcostal inferior vena cava", "SUPRASTERNAL": "suprasternal notch",
}

LV, MYO, LA, RV, RA = "left_ventricle", "lv_myocardium", "left_atrium", "right_ventricle", "right_atrium"
VIEW_STRUCTURES = {
    "A2C": [LV, MYO, LA, "mitral_valve", "pericardium"],
    "A3C": [LV, MYO, LA, "mitral_valve", "aortic_valve", "left_ventricular_outflow_tract", "aortic_root",
            "interventricular_septum", "pericardium"],
    "A4C": [LV, MYO, LA, RV, RA, "mitral_valve", "tricuspid_valve", "interatrial_septum", "interventricular_septum",
            "pericardium"],
    "A5C": [LV, MYO, LA, RV, RA, "mitral_valve", "tricuspid_valve", "aortic_valve", "left_ventricular_outflow_tract",
            "aortic_root", "interventricular_septum", "pericardium"],
    "PLAX": [LV, MYO, LA, RV, "mitral_valve", "aortic_valve", "left_ventricular_outflow_tract", "aortic_root",
             "right_ventricular_outflow_tract", "interventricular_septum", "descending_aorta", "pericardium"],
    "PSAX": [LV, MYO, RV, "interventricular_septum", "pericardium"],
    "PSAX_AV": [LA, RA, "aortic_valve", "tricuspid_valve", "pulmonic_valve", "right_ventricular_outflow_tract",
                "pulmonary_artery", "interatrial_septum"],
    "RVINF": [RV, RA, "tricuspid_valve", "coronary_sinus"],
    "SUBCOSTAL": [LV, LA, RV, RA, "mitral_valve", "tricuspid_valve", "interatrial_septum", "interventricular_septum",
                  "pericardium"],
    "SUBCOSTAL_IVC": ["inferior_vena_cava", RA],
    "SUPRASTERNAL": ["aortic_arch", "ascending_aorta", "descending_aorta"],
}


def prompt(view, structures=None):
    """Same wording as the pilot's common.prompt, for any Phase 2 view."""
    structures = structures or VIEW_STRUCTURES[view]
    legend = "; ".join(f"{NAMES[s]} = RGB{PALETTE[s]}" for s in structures)
    return (f"This is one frame of a transthoracic echocardiogram, {VIEW_NAME[view]} view (B-mode ultrasound). "
            "Produce a colour segmentation map of the cardiac structures, exactly the same size and alignment as the input, "
            f"with flat colours and no shading, text or outlines: {legend}. Paint every other pixel black, including "
            "everything outside the ultrasound sector. Leave a structure out if it is not visible in this frame.")


def decode(rgb, max_dist=90):
    """common.decode with the Phase 2 palette: label indices into list(PALETTE), and the unmatched fraction."""
    x = rgb.astype(np.int32)
    cols = np.array(list(PALETTE.values()), np.int32)
    dist = np.linalg.norm(x[..., None, :] - cols[None, None], axis=-1)
    black = np.linalg.norm(x, axis=-1) < 60
    lab = np.where((dist.min(-1) < max_dist) & ~black, dist.argmin(-1), -1)
    unmatched = float(((dist.min(-1) >= max_dist) & ~black).sum() / max((~black).sum(), 1))
    return lab, unmatched
