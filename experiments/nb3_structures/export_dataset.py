# experiments/nb3_structures/export_dataset.py

"""Copy the pilot into the NAS benchmark folder (the inference datasets registered in Notion "Inference Datasets").

<DEST>/
  README.md, SHA256SUMS.txt, models.csv, frames.parquet (the 400 CAMUS test frames; public CAMUS ids, no PHI)
  results.json, results.md, per_patient_ef.parquet, per_clip_temporal.parquet, figures/
  inference/<model>/  README.md, per_frame.parquet, masks/<frame_id>_r<rep>.npz (uint8 label map, labels in
                      labels.json), raw/<frame_id>_r<rep>.png (Nano Banana 3 output as returned), calls.parquet
                      (one row per API call: arm, frame, http status, seconds, tokens; no key, no prompt image)

Run after run_pilot.py, localiser_reference.py and score_pilot.py.
"""

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import score_pilot as S  # noqa: E402
import structures_v2 as V2  # noqa: E402

DEST = os.environ.get("NB3_DEST", "/media/data1/datasets/DeepEcho/benchmarks/camus_structure_segmentation")
O = C.OUT
ARM_MODEL = {"A": "nano_banana_3_armA_view_structures", "B": "nano_banana_3_armB_camus3",
             "C": "nano_banana_3_armC_fewshot", "D": "nano_banana_3_armD_structures_v2"}
LOCALISER_LABELS = {1: "left_ventricle", 2: "lv_myocardium", 3: "left_atrium", 4: "right_ventricle", 5: "right_atrium"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export_nb3(arm, frames, per_frame, calls):
    d = f"{DEST}/inference/{ARM_MODEL[arm]}"
    os.makedirs(f"{d}/masks", exist_ok=True)
    os.makedirs(f"{d}/raw", exist_ok=True)
    decode = V2.decode if arm == "D" else C.decode
    n = 0
    for row in frames.to_dict("records"):
        for rep in (0, 1):
            src = f"{O}/calls/{arm}/{row['frame_id']}_r{rep}.png"
            if not os.path.exists(src):
                continue
            _, gt = C.frame_and_mask(row)
            lab = S.clean_labels(decode(S.load_pred(arm, row["frame_id"], rep, gt.shape))[0])
            np.savez_compressed(f"{d}/masks/{row['frame_id']}_r{rep}.npz", labels=(lab + 1).astype(np.uint8))
            shutil.copy2(src, f"{d}/raw/{row['frame_id']}_r{rep}.png")
            n += 1
    json.dump({"0": "background", **{str(i + 1): s for i, s in enumerate(V2.PALETTE)}}, open(f"{d}/labels.json", "w"), indent=1)
    per_frame[per_frame.arm == arm].to_parquet(f"{d}/per_frame.parquet", index=False)
    calls[calls.arm == arm].to_parquet(f"{d}/calls.parquet", index=False)
    return n


def export_localiser(frames, per_frame):
    d = f"{DEST}/inference/structure_localiser_v3"
    os.makedirs(f"{d}/masks", exist_ok=True)
    for row in frames.to_dict("records"):
        m = S.load_v3(row["frame_id"])
        lab = np.zeros(m["lv"].shape, np.uint8)  # overlap order: epicardium ring, then cavities on top
        lab[m["epi"]] = 2
        for k, c in ((5, "ra"), (4, "rv"), (3, "la"), (1, "lv")):
            lab[m[c]] = k
        np.savez_compressed(f"{d}/masks/{row['frame_id']}_r0.npz", labels=lab)
    json.dump({"0": "background", **{str(k): v for k, v in LOCALISER_LABELS.items()}}, open(f"{d}/labels.json", "w"), indent=1)
    per_frame[per_frame.arm == "L"].to_parquet(f"{d}/per_frame.parquet", index=False)
    return len(frames)


def main():
    os.makedirs(DEST, exist_ok=True)
    frames = pd.read_csv(f"{O}/frames.csv")
    per_frame = pd.read_csv(f"{O}/per_frame.csv", low_memory=False)
    calls = pd.DataFrame([json.loads(x) for x in open(f"{O}/calls.log")])
    calls = calls[[c for c in calls.columns if c in ("t", "arm", "rep", "frame_id", "http", "image", "sec")]].join(
        pd.json_normalize(calls.get("usage", pd.Series([{}] * len(calls))).apply(lambda u: u or {})))
    frames.to_parquet(f"{DEST}/frames.parquet", index=False)
    models = []
    for arm in "ABCD":
        if os.path.isdir(f"{O}/calls/{arm}"):
            n = export_nb3(arm, frames, per_frame, calls)
            models.append(dict(model=ARM_MODEL[arm], kind="Nano Banana 3 (gemini-nano-banana-3, Google API)", arm=arm, masks=n))
    models.append(dict(model="structure_localiser_v3", kind="ResNet50 U-Net (lab model, NAS)", arm="L",
                       masks=export_localiser(frames, per_frame)))
    pd.DataFrame(models).to_csv(f"{DEST}/models.csv", index=False)
    for f in ("results.json", "results.md", "prompts.md"):
        if os.path.exists(f"{O}/{f}"):
            shutil.copy2(f"{O}/{f}", f"{DEST}/{f}")
    for f in ("per_patient_ef", "per_clip_temporal", "per_frame_run_to_run"):
        pd.read_csv(f"{O}/{f}.csv").to_parquet(f"{DEST}/{f}.parquet", index=False)
    shutil.copytree(f"{O}/figures", f"{DEST}/figures", dirs_exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy2(f"{here}/LICENCE_AND_APPROVALS.md", f"{DEST}/LICENCE_AND_APPROVALS.md")
    with open(f"{DEST}/SHA256SUMS.txt", "w") as out:
        for root, _, files in sorted(os.walk(DEST)):
            for f in sorted(files):
                p = os.path.join(root, f)
                if f != "SHA256SUMS.txt" and "/masks/" not in p and "/raw/" not in p:
                    out.write(f"{sha(p)}  {os.path.relpath(p, DEST)}\n")
    print("EXPORT_DONE", DEST, models)


if __name__ == "__main__":
    main()
