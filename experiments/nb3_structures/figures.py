# experiments/nb3_structures/figures.py

"""Summary figures for the CAMUS structure benchmark (run after score_pilot.py and localiser_reference.py).

- figures/summary_dice.png: Dice (mean, 95% patient-cluster bootstrap CI) per model, one panel per CAMUS structure,
  with the pilot's go thresholds. Colour = model family (lab model vs Nano Banana 3); each row is named on the axis.
- figures/compare_<arm>.png: the same frames side by side: raw | expert | structure_localiser_v3 | Nano Banana 3,
  for the best, two median and worst frames of that arm (mean Dice of the CAMUS structures it was asked for).
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import score_pilot as S  # noqa: E402
import structures_v2 as V2  # noqa: E402

O = C.OUT
F = f"{O}/figures"
LAB, NB3, REF = "#257de0", "#f47230", "#666666"  # palette slots 1-2 (dataviz reference), secondary text grey
ROWS = [("structure_localiser_v3", "localiser_v3_same_frames", LAB), ("Nano Banana 3 A: view structures", "arm_A", NB3),
        ("Nano Banana 3 B: CAMUS 3 classes", "arm_B", NB3), ("Nano Banana 3 C: B + 2 examples", "arm_C", NB3),
        ("Nano Banana 3 D: structures v2", "arm_D", NB3)]
PANELS = [("left_ventricle", "LV cavity", 0.90), ("lv_myocardium", "LV myocardium", 0.80), ("left_atrium", "Left atrium", 0.85)]


def summary(res):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (s, title, go) in zip(axes, PANELS):
        for i, (name, k, col) in enumerate(ROWS):
            v = (res.get(k) or {}).get(f"dice_{s}_edes")
            if not v or v[0] is None:
                ax.text(0.405, i, "not asked", va="center", color=REF, fontsize=8)
                continue
            ax.plot([v[1], v[2]], [i, i], color=col, lw=2, solid_capstyle="round")
            ax.plot(v[0], i, "o", ms=8, color=col, mec="white", mew=2)
            ax.text(v[0], i - 0.32, f"{v[0]:.2f}", ha="center", va="bottom", fontsize=8, color="#191919")
        ax.axvline(go, color=REF, lw=1, ls=(0, (4, 3)))
        ax.text(go + 0.005, -0.62, f"go ≥ {go:.2f}", ha="left", fontsize=8, color=REF)
        ax.set_title(title, fontsize=11, loc="left", color="#191919")
        ax.set_xlim(0.4, 1.0)
        ax.grid(axis="x", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors="#666666", length=0)
        ax.set_xlabel("Dice vs CAMUS expert (ED + ES)", color="#666666")
    axes[0].set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
    axes[0].set_ylim(len(ROWS) - 0.3, -0.7)
    handles = [plt.Line2D([], [], marker="o", ls="", color=LAB, ms=8, label="Lab model (U-Net)"),
               plt.Line2D([], [], marker="o", ls="", color=NB3, ms=8, label="Nano Banana 3 (prompted)")]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.suptitle(f"CAMUS test, {res['patients']} patients, 200 ED/ES frames: mean Dice with 95% CI", x=0.01, ha="left",
                 y=1.02, fontsize=12, color="#191919")
    fig.tight_layout()
    fig.savefig(f"{F}/summary_dice.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overlay(img, lab, palette_names):
    a = np.stack([img] * 3, -1).astype(float)
    rgb = np.zeros_like(a)
    for k, s in enumerate(palette_names):
        rgb[lab == k] = V2.PALETTE[s]
    m = lab >= 0
    a[m] = 0.35 * a[m] + 0.65 * rgb[m]
    return Image.fromarray(a.astype(np.uint8))


def v3_labels(m):
    lab = np.full(m["lv"].shape, -1)
    names = list(V2.PALETTE)
    lab[m["epi"]] = names.index("lv_myocardium")
    for c, s in (("ra", "right_atrium"), ("rv", "right_ventricle"), ("la", "left_atrium"), ("lv", "left_ventricle")):
        lab[m[c]] = names.index(s)
    return lab


def compare(per_frame, frames, arm):
    a0 = per_frame[(per_frame.arm == arm) & (per_frame.rep == 0) & per_frame.kind.isin(["ED", "ES"])].copy()
    cols = [c for c in ("dice_left_ventricle", "dice_lv_myocardium", "dice_left_atrium") if c in a0 and a0[c].notna().any()]
    if len(a0) < 8:
        return
    a0["score"] = a0[cols].mean(axis=1)
    a0 = a0.sort_values("score")
    n = len(a0)
    pick = [("best", a0.iloc[-1]), ("median", a0.iloc[n // 2]), ("median", a0.iloc[n // 2 - 1]), ("worst", a0.iloc[0])]
    l0 = per_frame[per_frame.arm == "L"].set_index("frame_id")
    try:
        font = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    fr, w, tiles = frames.set_index("frame_id"), 260, []
    names = list(V2.PALETTE)
    for tag, r in pick:
        row = fr.loc[r.frame_id].to_dict() | {"frame_id": r.frame_id}
        img, gt = C.frame_and_mask(row)
        h = int(round(img.shape[0] * w / img.shape[1]))
        gl = np.full(gt.shape, -1)
        for s, g in C.GT_LABEL.items():
            gl[gt == g] = names.index(s)
        dec = V2.decode if arm == "D" else C.decode
        pred = S.clean_labels(dec(S.load_pred(arm, r.frame_id, 0, gt.shape))[0])
        ims = [Image.fromarray(np.stack([img] * 3, -1)), overlay(img, gl, names),
               overlay(img, v3_labels(S.load_v3(r.frame_id)), names), overlay(img, pred, names)]
        t = Image.new("RGB", (4 * w + 30, h + 26), (14, 17, 23))
        d = ImageDraw.Draw(t)
        d.text((6, 4), f"{tag}: CAMUS {r.frame_id.replace('_', ' ')}", fill=(230, 230, 230), font=font)
        lv3 = l0.loc[r.frame_id, cols].mean()
        d.text((2 * (w + 10) + 4, 4), f"Dice {lv3:.3f}", fill=(147, 197, 253), font=font)
        d.text((3 * (w + 10) + 4, 4), f"Dice {r.score:.3f}", fill=(253, 186, 116), font=font)
        for k, im in enumerate(ims):
            t.paste(im.resize((w, h)), (k * (w + 10), 26))
        tiles.append(t)
    structs = V2.VIEW_STRUCTURES["A4C"] if arm == "D" else (C.VIEW_STRUCTURES["A4C"] if arm == "A" else C.CAMUS3)
    leg_h = 26 * ((len(structs) + 3) // 4) + 10
    out = Image.new("RGB", (4 * w + 30, 56 + sum(t.height for t in tiles) + leg_h), (14, 17, 23))
    d = ImageDraw.Draw(out)
    d.text((6, 6), f"Same frames, lab model vs Nano Banana 3 arm {arm} (mean Dice of {', '.join(c[5:] for c in cols)})",
           fill=(255, 255, 255), font=font)
    for k, s in enumerate(("Raw frame", "CAMUS expert", "structure_localiser_v3", f"Nano Banana 3 ({arm})")):
        d.text((k * (w + 10) + 8, 30), s, fill=(200, 200, 200), font=font)
    y = 56
    for t in tiles:
        out.paste(t, (0, y))
        y += t.height
    for k, s in enumerate(structs):
        x0, y0 = 8 + (k % 4) * 270, y + 6 + (k // 4) * 26
        d.rectangle([x0, y0, x0 + 14, y0 + 14], fill=V2.PALETTE[s])
        d.text((x0 + 20, y0), s.replace("_", " "), fill=(220, 220, 220), font=font)
    out.save(f"{F}/compare_{arm}.png")


def main():
    os.makedirs(F, exist_ok=True)
    res = json.load(open(f"{O}/results.json"))
    summary(res)
    per_frame = pd.read_csv(f"{O}/per_frame.csv", low_memory=False)
    frames = pd.read_csv(f"{O}/frames.csv")
    for arm in "ABCD":
        compare(per_frame, frames, arm)
    print("FIGURES_DONE", sorted(os.listdir(F)))


if __name__ == "__main__":
    main()
