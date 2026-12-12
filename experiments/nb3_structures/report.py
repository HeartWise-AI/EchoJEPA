# experiments/nb3_structures/report.py

"""results.md and prompts.md from results.json (score_pilot.py), with the published and internal references and the
go/no-go rule of the pilot."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import run_pilot as R  # noqa: E402
import structures_v2 as V2  # noqa: E402

O = C.OUT
MODELS = [("structure_localiser_v3 (lab U-Net)", "localiser_v3_same_frames"),
          ("Nano Banana 3, A: view structures", "arm_A"), ("Nano Banana 3, B: CAMUS 3 classes", "arm_B"),
          ("Nano Banana 3, C: B + 2 examples", "arm_C"), ("Nano Banana 3, D: structures v2", "arm_D")]
GO = {"left_ventricle": 0.90, "lv_myocardium": 0.80, "left_atrium": 0.85}

# Leclerc et al., IEEE TMI 2019 (doi:10.1109/TMI.2019.2900516), Tables III and IV: U-Net 2, 10-fold cross-validation
# on the 406 good + medium quality patients (not the 50-patient test split used here); dH there is the maximum
# Hausdorff distance, not HD95. The paper gives no LA Dice.
PAPER = {"lv_ed": 0.939, "lv_es": 0.916, "epi_ed": 0.954, "epi_es": 0.945, "ef_mae": 5.3, "ef_bias": "-1.0 ± 7.1",
         "ef_r": 0.823, "inter_lv_ed": "0.886-0.921", "inter_ef_mae": "8.5-13.4", "intra_ef_mae": 0.9}
# Notion "Apical structure masks for RADAR" (2026-11-29): MedSAM2 from the localiser-ensemble box, CAMUS test ED/ES.
MEDSAM2 = {"A2C": (0.927, 0.864, 0.910), "A4C": (0.942, 0.864, 0.929)}


def f(x, d=3):
    if not x or x[0] is None:
        return "–"
    return f"{x[0]:.{d}f} ({x[1]:.{d}f}–{x[2]:.{d}f})"


def main():
    r = json.load(open(f"{O}/results.json"))
    L = []
    w = L.append
    w("# Nano Banana 3 as a segmentation teacher: CAMUS structures benchmark (2026-12-11)\n")
    w(f"- Data: CAMUS public test split, {r['patients']} patients, A2C + A4C, {r['frames']} frames (ED, ES and 2 frames "
      "between them). Leclerc et al., IEEE TMI 2019, doi:10.1109/TMI.2019.2900516, CC BY-NC-SA 4.0. No MHI or other "
      "patient images were sent to the API.")
    w(f"- Calls: {r['calls']['total']} ({r['calls']['http_200_with_image']} returned an image), by arm "
      f"{r['calls']['by_arm']}. Tokens: {r['tokens']}. Spend counted by the budget guard "
      f"${r['spend_counted_usd']} (at $0.05/call); estimated from tokens ${r['spend_estimated_usd']}. Actual: Google "
      "billing console.")
    w("- Scores: Dice vs the CAMUS expert masks on ED and ES (CAMUS has expert masks for these two frames), run 0. "
      "Mean (95% patient-cluster bootstrap CI). n = frames. LV epicardium = cavity + myocardium (the paper's LVEpi).\n")

    w("## Dice by model (ED + ES, both views)\n")
    w("| Model | LV cavity | LV myocardium | LV epicardium | LA | HD95 LV (mm) | n |")
    w("|---|---|---|---|---|---|---|")
    for name, k in MODELS:
        a = r.get(k)
        if not a:
            continue
        n = (a.get("dice_left_ventricle_edes") or [0, 0, 0, 0])[3]
        w(f"| {name} | {f(a.get('dice_left_ventricle_edes'))} | {f(a.get('dice_lv_myocardium_edes'))} | "
          f"{f(a.get('dice_lv_epicardium_edes'))} | {f(a.get('dice_left_atrium_edes'))} | "
          f"{f(a.get('hd95_mm_left_ventricle_edes'), 1)} | {n} |")
    w(f"| CAMUS paper U-Net 2 (other split, see note) | {PAPER['lv_ed']} ED / {PAPER['lv_es']} ES | – | "
      f"{PAPER['epi_ed']} ED / {PAPER['epi_es']} ES | not reported | – | 406 patients, 10-fold |")
    w(f"| MedSAM2 from localiser box (Notion, 2026-11-29) | {MEDSAM2['A2C'][0]} A2C / {MEDSAM2['A4C'][0]} A4C | "
      f"{MEDSAM2['A2C'][1]} / {MEDSAM2['A4C'][1]} | – | {MEDSAM2['A2C'][2]} / {MEDSAM2['A4C'][2]} | – | 200 frames |")
    w(f"\nInter-observer LV-cavity Dice at ED in the CAMUS paper: {PAPER['inter_lv_ed']}.\n")

    w("## By view\n")
    w("| Model | LV A2C | LV A4C | LA A2C | LA A4C | Myocardium A2C | Myocardium A4C |")
    w("|---|---|---|---|---|---|---|")
    for name, k in MODELS:
        a = r.get(k)
        if a:
            w(f"| {name} | " + " | ".join(f(a.get(f"dice_{s}_edes_{v}")) for s in ("left_ventricle", "left_atrium", "lv_myocardium")
                                          for v in ("A2C", "A4C")) + " |")

    w("\n## EF (biplane area-length from ED/ES LV masks) vs CAMUS EF\n")
    w("| Model | MAE (points) | Bias | Pearson r |")
    w("|---|---|---|---|")
    fl = r.get("ef_method_floor", {})
    w(f"| Expert masks, same method (method floor) | {f(fl.get('mae_area_length_on_expert_masks_vs_camus'), 1)} | "
      f"{f(fl.get('bias'), 1)} | – |")
    for name, k in MODELS:
        a = r.get(k)
        if a:
            w(f"| {name} | {f(a.get('ef_mae_vs_camus'), 1)} | {f(a.get('ef_bias_vs_camus'), 1)} | {a.get('ef_r_vs_camus')} |")
    w(f"| CAMUS paper U-Net 2 (Simpson, other split) | {PAPER['ef_mae']} | {PAPER['ef_bias']} | {PAPER['ef_r']} |")

    w("\n## Nano Banana 3: reliability and structures without CAMUS masks\n")
    w("| Arm | Run-to-run Dice LV | Run-to-run LA | Outside sector | Unmatched colour | Frames with an unrequested structure | RV vs localiser (A4C) | RA vs localiser (A4C) |")
    w("|---|---|---|---|---|---|---|---|")
    for arm in "ABCD":
        a = r.get(f"arm_{arm}")
        if not a:
            continue
        rr = a.get("run_to_run_dice", {})
        w(f"| {arm} | {f(rr.get('left_ventricle'))} | {f(rr.get('left_atrium'))} | {f(a.get('outside_sector'))} | "
          f"{f(a.get('unmatched_colour'))} | {f(a.get('frames_with_hallucination'))} | "
          f"{f(a.get('dice_vs_localiser_v3_right_ventricle_A4C'))} | {f(a.get('dice_vs_localiser_v3_right_atrium_A4C'))} |")
    for arm in "AD":
        a = r.get(f"arm_{arm}")
        if a:
            drawn = {k[6:]: v[0] for k, v in a.items() if k.startswith("drawn_")}
            w(f"\nArm {arm}, share of frames where each requested structure was drawn: "
              + ", ".join(f"{s} {v:.2f}" for s, v in sorted(drawn.items())))
    t = r.get("temporal_arm_B")
    if t:
        w("\n## Frame-to-frame (arm B, ED → mid → mid → ES)\n")
        for k, v in t.items():
            w(f"- {k}: {f(v)}")

    w("\n## Go / no-go (rule set before the run)\n")
    full = [k for _, k in MODELS[1:] if r.get(k) and (r[k].get("dice_left_ventricle_edes") or [0, 0, 0, 0])[3] >= 100]
    best = {s: max([(r[k].get(f"dice_{s}_edes") or [0])[0] or 0 for k in full] or [0]) for s in GO}  # arms with >= 100 frames
    rr_best = max(((r.get(f"arm_{a}") or {}).get("run_to_run_dice", {}).get("left_ventricle") or [0])[0] or 0 for a in "AB")
    ef_best = min(((r.get(f"arm_{a}") or {}).get("ef_mae_vs_camus") or [99])[0] or 99 for a in "ABCD")
    checks = [(f"LV cavity Dice ≥ {GO['left_ventricle']}", best["left_ventricle"]),
              (f"LV myocardium Dice ≥ {GO['lv_myocardium']}", best["lv_myocardium"]),
              (f"LA Dice ≥ {GO['left_atrium']}", best["left_atrium"])]
    ok = True
    for (label, v), thr in zip(checks, GO.values()):
        ok &= v >= thr
        w(f"- {label}: best arm {v:.3f} → {'pass' if v >= thr else 'FAIL'}")
    ok &= rr_best >= 0.90 and ef_best <= 5
    w(f"- Run-to-run LV Dice ≥ 0.90: best arm {rr_best:.3f} → {'pass' if rr_best >= 0.90 else 'FAIL'}")
    w(f"- EF MAE within about 5 points: best arm {ef_best:.1f} → {'pass' if ef_best <= 5 else 'FAIL'}")
    w(f"\n**Verdict: {'GO' if ok else 'NO-GO'}.**\n")
    open(f"{O}/results.md", "w").write("\n".join(L) + "\n")

    P = ["# Exact prompts\n", "Each call: the prompt text, then the frame as PNG; responseModalities IMAGE + TEXT; "
         "model gemini-nano-banana-3.\n"]
    for v in ("A2C", "A4C"):
        P += [f"## Arm A, {v}\n", "```", C.prompt(v, C.VIEW_STRUCTURES[v]), "```\n",
              f"## Arms B and C, {v} (C adds 2 CAMUS training examples before the frame: "
              f"{R.FEWSHOT_PATIENTS}, ED, image + colour mask)\n", "```", C.prompt(v, C.CAMUS3), "```\n",
              f"## Arm D, {v}\n", "```", V2.prompt(v), "```\n"]
    open(f"{O}/prompts.md", "w").write("\n".join(P))
    print("\n".join(L))


if __name__ == "__main__":
    main()
