# experiments/nb3_structures/score_pilot.py

"""Score the Nano Banana 3 CAMUS pilot (run_pilot.py outputs) against the CAMUS masks.

Per frame: Dice and Hausdorff95 (mm) per structure; share of drawn pixels outside the ultrasound sector; share of
non-black pixels matching no palette colour; hallucinated structures (a blob of at least MIN_BLOB pixels in the colour
of a structure that was not asked for). Per pair of runs: run-to-run Dice. Per clip (arm B): Dice on the 2 frames
between ED and ES (CAMUS semi-automatic masks) and agreement of the LV-area curve with the ground truth. Per patient:
LVEF by the biplane area-length method (A2C + A4C, ED and ES), against the CAMUS EF (biplane Simpson from expert
contours) and against the same method on the expert masks. 95% CIs: patient-cluster bootstrap (2,000 resamples).

Writes results.json, results.md, per_frame.csv, per_patient_ef.csv, per_clip_temporal.csv and figures/ in the output
folder.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.measure import regionprops

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import structures_v2 as V2  # noqa: E402

O = C.OUT
F = f"{O}/figures"
NAMES = list(V2.PALETTE)  # pilot palette + Phase 2 colours (same indices for the pilot structures)
SPACING = 0.308  # mm per pixel, every CAMUS frame (isotropic)
MIN_BLOB = 300   # px (~28 mm²): smaller specks are anti-aliased edges, not structures
MIN_HALF_WIDTH = 2.5  # px: thinner components are 1-2 px blend lines along a colour boundary (red+green decodes as
#                       pericardium brown, blue+black as dark blue). Thinnest real structures (valves) measured >= 3.0.
RNG = np.random.default_rng(0)


def load_pred(arm, frame_id, rep, shape):
    p = f"{O}/calls/{arm}/{frame_id}_r{rep}.png"
    if not os.path.exists(p):
        return None
    rgb = np.array(Image.open(p).convert("RGB").resize((shape[1], shape[0]), Image.NEAREST))
    return rgb


def load_v3(frame_id):
    """structure_localiser_v3 masks for the frame (localiser_reference.py), or None."""
    f = f"{O}/localiser_v3/{frame_id}.npz"
    if not os.path.exists(f):
        return None
    m = np.load(f)
    return {k: m[k] > 0 for k in m.files}


V3_OF = {"right_ventricle": "rv", "right_atrium": "ra"}  # structures with no CAMUS mask, scored against v3


def clean_labels(lab):
    """Per structure: drop blobs smaller than MIN_BLOB (anti-aliased edges between two flat colours)."""
    out = np.full(lab.shape, -1, int)
    for k in np.unique(lab):
        if k < 0:
            continue
        m, n = ndi.label(lab == k)
        if n:
            sizes = ndi.sum(np.ones_like(m), m, range(1, n + 1))
            half = ndi.maximum(ndi.distance_transform_edt(m > 0), m, range(1, n + 1))
            keep = np.isin(m, 1 + np.flatnonzero((sizes >= MIN_BLOB) & (np.asarray(half) >= MIN_HALF_WIDTH)))
            out[keep] = k
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def hd95(a, b):
    if not a.any() or not b.any():
        return np.nan
    ea, eb = a & ~ndi.binary_erosion(a), b & ~ndi.binary_erosion(b)
    da, db = ndi.distance_transform_edt(~eb), ndi.distance_transform_edt(~ea)
    return float(np.percentile(np.concatenate([da[ea], db[eb]]), 95) * SPACING)


def area_length(mask):
    """Area (mm²) and long axis (mm) of the LV cavity: area and major axis of its largest blob."""
    if not mask.any():
        return np.nan, np.nan
    lab, n = ndi.label(mask)
    big = lab == 1 + int(np.argmax(ndi.sum(mask, lab, range(1, n + 1))))
    rp = regionprops(big.astype(int))[0]
    return big.sum() * SPACING ** 2, rp.major_axis_length * SPACING


def biplane_volume(a2, l2, a4, l4):
    """Biplane area-length: V = 8 A2C A4C / (3 pi L), L the shorter long axis; mm³ -> ml."""
    return 8 * a2 * a4 / (3 * np.pi * min(l2, l4)) / 1000


def boot(values, groups, n=2000):
    v = pd.Series(np.asarray(values, float), index=np.asarray(groups))
    v = v[np.isfinite(v)]
    if not len(v):
        return [None, None, None, 0]
    g = v.groupby(level=0).agg(["sum", "count"])
    keys = g.index.to_numpy()
    means = []
    for _ in range(n):
        s = g.loc[RNG.choice(keys, len(keys))]
        means.append(s["sum"].sum() / s["count"].sum())
    return [round(float(v.mean()), 3), round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3), int(len(v))]


def score_frames(frames):
    rows, pair_rows = [], []
    for row in frames.to_dict("records"):
        img, gt = C.frame_and_mask(row)
        sec = C.sector_mask(img)
        v3 = load_v3(row["frame_id"])
        for arm in "ABCD":
            asked = {"A": C.VIEW_STRUCTURES[row["view"]], "D": V2.VIEW_STRUCTURES[row["view"]]}.get(arm, C.CAMUS3)
            labs = {}
            for rep in (0, 1):
                rgb = load_pred(arm, row["frame_id"], rep, gt.shape)
                if rgb is None:
                    continue
                raw, unmatched = (V2.decode if arm == "D" else C.decode)(rgb)
                lab = clean_labels(raw)
                labs[rep] = lab
                rec = dict(arm=arm, rep=rep, patient=row["patient"], view=row["view"], kind=row["kind"], frame_id=row["frame_id"],
                           unmatched_colour=unmatched)
                drawn = lab >= 0
                rec["outside_sector"] = float((drawn & ~sec).sum() / max(drawn.sum(), 1))
                halluc = [NAMES[k] for k in np.unique(lab) if k >= 0 and NAMES[k] not in asked]
                rec["hallucinated"] = "|".join(halluc)
                rec["n_hallucinated"] = len(halluc)
                for s in asked:
                    rec[f"present_{s}"] = bool((lab == NAMES.index(s)).any())
                if v3 is not None and row["view"] == "A4C":
                    for s, c in V3_OF.items():
                        if s in asked and v3[c].sum() >= MIN_BLOB:
                            rec[f"agree_v3_{s}"] = dice(lab == NAMES.index(s), v3[c])
                for s, g in C.GT_LABEL.items():
                    if arm == "A" and s == "lv_myocardium":
                        continue
                    p = lab == NAMES.index(s)
                    rec[f"dice_{s}"] = dice(p, gt == g)
                    rec[f"hd95_{s}"] = hd95(p, gt == g)
                    rec[f"area_{s}"] = float(p.sum() * SPACING ** 2)
                if arm != "A":  # CAMUS paper's LVEpi: the region inside the epicardial border (cavity + myocardium)
                    epi = np.isin(lab, [NAMES.index("left_ventricle"), NAMES.index("lv_myocardium")])
                    rec["dice_lv_epicardium"] = dice(epi, np.isin(gt, [1, 2]))
                    rec["hd95_lv_epicardium"] = hd95(epi, np.isin(gt, [1, 2]))
                rec["quality"] = row["quality"]
                a, ln = area_length(lab == NAMES.index("left_ventricle"))
                rec["lv_area_mm2"], rec["lv_length_mm"] = a, ln
                rows.append(rec)
            if 0 in labs and 1 in labs:
                pr = dict(arm=arm, patient=row["patient"], view=row["view"], kind=row["kind"], frame_id=row["frame_id"])
                for s in asked:
                    k = NAMES.index(s)
                    pr[f"r2r_{s}"] = dice(labs[0] == k, labs[1] == k)
                pair_rows.append(pr)
        if v3 is not None:
            rec = dict(arm="L", rep=0, patient=row["patient"], view=row["view"], kind=row["kind"], frame_id=row["frame_id"],
                       quality=row["quality"])
            pm = {"left_ventricle": v3["lv"], "lv_myocardium": v3["epi"] & ~v3["lv"], "left_atrium": v3["la"],
                  "lv_epicardium": v3["epi"]}
            gm = {"left_ventricle": gt == 1, "lv_myocardium": gt == 2, "left_atrium": gt == 3, "lv_epicardium": np.isin(gt, [1, 2])}
            for s in pm:
                rec[f"dice_{s}"], rec[f"hd95_{s}"] = dice(pm[s], gm[s]), hd95(pm[s], gm[s])
            rec["lv_area_mm2"], rec["lv_length_mm"] = area_length(v3["lv"])
            rows.append(rec)
        a, ln = area_length(gt == 1)
        rows.append(dict(arm="GT", rep=0, patient=row["patient"], view=row["view"], kind=row["kind"], frame_id=row["frame_id"],
                         lv_area_mm2=a, lv_length_mm=ln))
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def ef_table(df, frames):
    ef_cfg = frames.groupby("patient").ef_cfg.first()  # CAMUS EF (2CH and 4CH cfgs carry the same patient EF)
    out = []
    for arm in ("GT", "A", "B", "C", "D", "L"):
        d = df[(df.arm == arm) & (df.rep == 0) & df.kind.isin(["ED", "ES"])].set_index(["patient", "view", "kind"])
        for p in ef_cfg.index:
            try:
                v = {k: biplane_volume(d.loc[(p, "A2C", k), "lv_area_mm2"], d.loc[(p, "A2C", k), "lv_length_mm"],
                                       d.loc[(p, "A4C", k), "lv_area_mm2"], d.loc[(p, "A4C", k), "lv_length_mm"]) for k in ("ED", "ES")}
            except KeyError:
                continue
            ef = 100 * (v["ED"] - v["ES"]) / v["ED"] if v["ED"] else np.nan
            out.append(dict(arm=arm, patient=p, edv_ml=v["ED"], esv_ml=v["ES"], ef=ef, ef_camus=ef_cfg[p]))
    e = pd.DataFrame(out)
    gt = e[e.arm == "GT"].set_index("patient").ef
    e["ef_gt_area_length"] = e.patient.map(gt)
    e["err_vs_camus"] = e.ef - e.ef_camus
    e["err_vs_gt_method"] = e.ef - e.ef_gt_area_length
    return e


def temporal(df):
    """Arm B, run 0: per clip, the LV-area curve over ED, mid1, mid2, ES against the ground-truth curve."""
    out = []
    b, g = df[(df.arm == "B") & (df.rep == 0)], df[df.arm == "GT"]
    order = ["ED", "mid1", "mid2", "ES"]
    for (p, v), d in b.groupby(["patient", "view"]):
        d = d.set_index("kind").reindex(order)
        gg = g[(g.patient == p) & (g.view == v)].set_index("kind").reindex(order)
        pa, ga = d.lv_area_mm2.to_numpy(float), gg.lv_area_mm2.to_numpy(float)
        if np.isnan(pa).any() or np.isnan(ga).any():
            continue
        out.append(dict(patient=p, view=v, mid_dice_lv=float(d.loc[["mid1", "mid2"], "dice_left_ventricle"].mean()),
                        area_curve_r=float(np.corrcoef(pa, ga)[0, 1]) if pa.std() and ga.std() else np.nan,
                        area_curve_mape=float(np.mean(np.abs(pa / pa[0] - ga / ga[0]))),
                        monotonic_pred=bool(np.all(np.diff(pa) <= 0)), monotonic_gt=bool(np.all(np.diff(ga) <= 0))))
    return pd.DataFrame(out)


def gallery(df, frames, arm, sub, title, fname, structures):
    try:
        font = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    w, rows_ = 300, []
    fr = frames.set_index("frame_id")
    for _, r in sub.iterrows():
        row = fr.loc[r.frame_id].to_dict() | {"frame_id": r.frame_id}
        img, gt = C.frame_and_mask(row)
        h = int(round(img.shape[0] * w / img.shape[1]))
        raw = np.stack([img] * 3, -1)
        lab = clean_labels((V2.decode if arm == "D" else C.decode)(load_pred(arm, r.frame_id, int(r.rep), gt.shape))[0])
        pred = np.zeros(gt.shape + (3,), np.uint8)  # draw what is scored: decoded, cleaned labels
        for k, s in enumerate(NAMES):
            pred[lab == k] = V2.PALETTE[s]

        def over(rgb):
            a = raw.copy()
            k = rgb.sum(-1) > 0
            a[k] = (0.35 * a[k] + 0.65 * rgb[k]).astype(np.uint8)
            return Image.fromarray(a).resize((w, h))
        gt_rgb = C.colour_mask(gt)
        tile = Image.new("RGB", (3 * w + 20, h + 26), (14, 17, 23))
        d = ImageDraw.Draw(tile)
        d.text((6, 4), f"CAMUS {r.frame_id.replace('_', ' ')}", fill=(230, 230, 230), font=font)
        d.text((2 * w + 30, 4), f"Dice {r.score:.3f}", fill=(110, 231, 183), font=font)
        for k, t in enumerate((Image.fromarray(raw).resize((w, h)), over(gt_rgb), over(pred))):
            tile.paste(t, (k * (w + 10), 26))
        rows_.append(tile)
    leg_h = 26 * ((len(structures) + 2) // 3) + 10
    out = Image.new("RGB", (3 * w + 20, 56 + sum(t.height for t in rows_) + leg_h), (14, 17, 23))
    d = ImageDraw.Draw(out)
    d.text((6, 6), title, fill=(255, 255, 255), font=font)
    for k, t in enumerate(("Raw frame", "CAMUS ground truth", "Nano Banana 3")):
        d.text((k * (w + 10) + 70, 30), t, fill=(200, 200, 200), font=font)
    y = 56
    for t in rows_:
        out.paste(t, (0, y))
        y += t.height
    for k, s in enumerate(structures):
        x0, y0 = 8 + (k % 3) * 310, y + 6 + (k // 3) * 26
        d.rectangle([x0, y0, x0 + 14, y0 + 14], fill=V2.PALETTE[s])
        d.text((x0 + 20, y0), s.replace("_", " "), fill=(220, 220, 220), font=font)
    out.save(f"{F}/{fname}")


def main():
    os.makedirs(F, exist_ok=True)
    frames = pd.read_csv(f"{O}/frames.csv")
    df, pairs = score_frames(frames)
    df.to_csv(f"{O}/per_frame.csv", index=False)
    pairs.to_csv(f"{O}/per_frame_run_to_run.csv", index=False)
    ef = ef_table(df, frames)
    ef.to_csv(f"{O}/per_patient_ef.csv", index=False)
    tm = temporal(df)
    tm.to_csv(f"{O}/per_clip_temporal.csv", index=False)

    res = {"frames": len(frames), "patients": int(frames.patient.nunique())}
    calls = [json.loads(x) for x in open(f"{O}/calls.log")]
    res["calls"] = {"total": len(calls), "http_200_with_image": sum(1 for c in calls if c.get("image")),
                    "by_arm": pd.Series([c["arm"] for c in calls]).value_counts().to_dict()}
    tok = {k: int(sum((c.get("usage") or {}).get(k, 0) for c in calls)) for k in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")}
    res["tokens"] = tok
    res["spend_counted_usd"] = round(len(calls) * 0.05, 2)
    # coronary calibration: ~$0.045 for 1,186 in + 1,120 image out + 2,467 thinking tokens
    res["spend_estimated_usd"] = round(0.045 * sum(tok.values()) / (1186 + 1120 + 2467), 2)
    secs = [c for c in calls if c.get("image")]
    for arm in "ABCDL":
        a0 = df[(df.arm == arm) & (df.rep == 0)]
        if not len(a0):
            continue
        if arm == "L":  # same-frame baseline: the lab's structure_localiser_v3
            r = {}
            se = a0[a0.kind.isin(["ED", "ES"])]
            for s in ("left_ventricle", "lv_myocardium", "left_atrium", "lv_epicardium"):
                r[f"dice_{s}_edes"] = boot(se[f"dice_{s}"], se.patient)
                r[f"hd95_mm_{s}_edes"] = boot(se[f"hd95_{s}"], se.patient)
                for v in ("A2C", "A4C"):
                    sv = se[se.view == v]
                    r[f"dice_{s}_edes_{v}"] = boot(sv[f"dice_{s}"], sv.patient)
            e = ef[ef.arm == "L"]
            r["ef_mae_vs_camus"] = boot(e.err_vs_camus.abs(), e.patient)
            r["ef_bias_vs_camus"] = boot(e.err_vs_camus, e.patient)
            r["ef_r_vs_camus"] = round(float(e[["ef", "ef_camus"]].corr().iloc[0, 1]), 3) if len(e) > 2 else None
            res["localiser_v3_same_frames"] = r
            continue
        r = {}
        sub_ed_es = a0[a0.kind.isin(["ED", "ES"])]
        for s in list(C.GT_LABEL) + ["lv_epicardium"]:
            if f"dice_{s}" in a0 and a0[f"dice_{s}"].notna().any():
                r[f"dice_{s}_edes"] = boot(sub_ed_es[f"dice_{s}"], sub_ed_es.patient)
                gm = sub_ed_es[sub_ed_es.quality.isin(["Good", "Medium"])]
                r[f"dice_{s}_edes_good_medium"] = boot(gm[f"dice_{s}"], gm.patient)
                for k in ("ED", "ES"):
                    sk = sub_ed_es[sub_ed_es.kind == k]
                    r[f"dice_{s}_{k}"] = boot(sk[f"dice_{s}"], sk.patient)
                r[f"hd95_mm_{s}_edes"] = boot(sub_ed_es[f"hd95_{s}"], sub_ed_es.patient)
                for v in ("A2C", "A4C"):
                    sv = sub_ed_es[sub_ed_es.view == v]
                    r[f"dice_{s}_edes_{v}"] = boot(sv[f"dice_{s}"], sv.patient)
        r["outside_sector"] = boot(a0.outside_sector, a0.patient)
        r["unmatched_colour"] = boot(a0.unmatched_colour, a0.patient)
        r["frames_with_hallucination"] = boot(a0.n_hallucinated > 0, a0.patient)
        r["hallucinated_structures"] = pd.Series("|".join(a0.hallucinated.fillna("")).split("|")).replace("", np.nan).dropna().value_counts().to_dict()
        if arm in "AD":
            vs = (C if arm == "A" else V2).VIEW_STRUCTURES
            for s in V3_OF:
                c = f"agree_v3_{s}"
                if c in a0 and a0[c].notna().any():
                    r[f"dice_vs_localiser_v3_{s}_A4C"] = boot(a0[c], a0.patient)
            for s in sorted(set(vs["A2C"] + vs["A4C"])):
                if f"present_{s}" in a0:
                    r[f"drawn_{s}"] = boot(a0[f"present_{s}"].astype(float), a0.patient)
        p = pairs[pairs.arm == arm] if len(pairs) else pairs
        if len(p):
            r["run_to_run_dice"] = {c[4:]: boot(p[c], p.patient) for c in p.columns if c.startswith("r2r_") and p[c].notna().any()}
        e = ef[ef.arm == arm]
        r["ef_mae_vs_camus"] = boot(e.err_vs_camus.abs(), e.patient)
        r["ef_bias_vs_camus"] = boot(e.err_vs_camus, e.patient)
        r["ef_r_vs_camus"] = round(float(e[["ef", "ef_camus"]].corr().iloc[0, 1]), 3) if len(e) > 2 else None
        r["ef_mae_vs_gt_area_length"] = boot(e.err_vs_gt_method.abs(), e.patient)
        r["sec_per_call_median"] = float(np.median([c["sec"] for c in [json.load(open(f)) for f in glob.glob(f"{O}/calls/{arm}/*.json")] if c.get("sec")]))
        res[f"arm_{arm}"] = r
    g = ef[ef.arm == "GT"]
    res["ef_method_floor"] = {"mae_area_length_on_expert_masks_vs_camus": boot(g.err_vs_camus.abs(), g.patient),
                              "bias": boot(g.err_vs_camus, g.patient)}
    if len(tm):
        res["temporal_arm_B"] = {"mid_frame_lv_dice": boot(tm.mid_dice_lv, tm.patient), "lv_area_curve_r": boot(tm.area_curve_r, tm.patient),
                                 "lv_area_curve_mean_abs_diff_normalised": boot(tm.area_curve_mape, tm.patient),
                                 "monotonic_ed_to_es_pred": boot(tm.monotonic_pred.astype(float), tm.patient),
                                 "monotonic_ed_to_es_gt": boot(tm.monotonic_gt.astype(float), tm.patient)}
    json.dump(res, open(f"{O}/results.json", "w"), indent=1, default=str)

    # galleries: mean Dice over the CAMUS structures scored for that arm, run 0, ED/ES frames
    for arm in "ABCD":
        a0 = df[(df.arm == arm) & (df.rep == 0) & df.kind.isin(["ED", "ES"])].copy()
        cols = [c for c in ("dice_left_ventricle", "dice_lv_myocardium", "dice_left_atrium") if c in a0 and a0[c].notna().any()]
        if len(a0) < 8:
            continue
        a0["score"] = a0[cols].mean(axis=1)
        a0 = a0.sort_values("score")
        st = {"A": C.VIEW_STRUCTURES["A4C"], "D": V2.VIEW_STRUCTURES["A4C"]}.get(arm, C.CAMUS3)
        n = len(a0)
        gallery(df, frames, arm, a0.tail(4)[::-1], f"Nano Banana 3, arm {arm}: best 4 of {n} (mean Dice of {', '.join(c[5:] for c in cols)})", f"{arm}_best.png", st)
        gallery(df, frames, arm, a0.iloc[n // 2 - 2: n // 2 + 2], f"Nano Banana 3, arm {arm}: median 4 of {n}", f"{arm}_median.png", st)
        gallery(df, frames, arm, a0.head(4), f"Nano Banana 3, arm {arm}: worst 4 of {n}", f"{arm}_worst.png", st)
        if arm in "AD":
            vs = (C if arm == "A" else V2).VIEW_STRUCTURES
            for v in ("A2C", "A4C"):
                av = a0[a0.view == v]
                gallery(df, frames, arm, av.tail(4)[::-1], f"Nano Banana 3, arm {arm} {v}: best 4 of {len(av)}", f"{arm}_{v}_best.png", vs[v])
                gallery(df, frames, arm, av.head(4), f"Nano Banana 3, arm {arm} {v}: worst 4 of {len(av)}", f"{arm}_{v}_worst.png", vs[v])
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
