# experiments/nb3_structures/localiser_reference.py

"""Run the lab's apical segmentation model (structure_localiser_v3, ResNet50 U-Net: LV cavity, LV epicardium, LA, RV,
RA) on the pilot's CAMUS frames, so Nano Banana 3 can be compared with it on the same frames and, for RV and RA (no
CAMUS ground truth), scored as agreement with it.

The model follows its own infer.py: grey frame, outside the sector zeroed, 256x256 (INTER_AREA), ImageNet
normalisation, sigmoid > 0.5, largest component per structure, inside the sector; masks resized back to the CAMUS
frame (nearest). It runs on CPU by default (400 frames), so it never competes with running GPU jobs.

Caveat for every number: v3 was trained on CAMUS train (+ TED, whose patients are CAMUS patients, 4 of them outside
CAMUS train), so on the CAMUS test frames it is an in-distribution model, not an external one.

Writes <OUT>/localiser_v3/<frame_id>.npz (uint8 masks lv, epi, la, rv, ra at the CAMUS frame size).
"""

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

V3 = "/media/data1/datasets/DeepEcho/models/structure_localiser_v3"
CH = ["lv", "epi", "la", "rv", "ra"]
S = 256


def load(device):
    sys.path.insert(0, f"{V3}/code")
    from model import UNet  # the published model definition, not a copy
    net = UNet(pretrained=False, encoder="resnet50", n_out=5)
    net.load_state_dict(torch.load(f"{V3}/localiser3_r50.pt", map_location=device))
    return net.to(device).eval()


def largest(m):
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    return lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))


@torch.no_grad()
def predict(net, img, device):
    fan = C.sector_mask(img)
    x = cv2.resize(np.where(fan, img, 0).astype(np.uint8), (S, S), interpolation=cv2.INTER_AREA)
    fan_s = cv2.resize(fan.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
    t = torch.from_numpy(x).float()[None, None].to(device) / 255
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    p = torch.sigmoid(net((t.expand(-1, 3, -1, -1) - mean) / std))[0].float().cpu().numpy()
    out = {}
    for j, c in enumerate(CH):
        m = largest(p[j] > 0.5) & fan_s
        out[c] = cv2.resize(m.astype(np.uint8), img.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(8)
    out = f"{C.OUT}/localiser_v3"
    os.makedirs(out, exist_ok=True)
    frames = pd.read_csv(f"{C.OUT}/frames.csv")
    net = load(a.device)
    n = 0
    for row in frames.to_dict("records"):
        f = f"{out}/{row['frame_id']}.npz"
        if os.path.exists(f):
            continue
        img, _ = C.frame_and_mask(row)
        m = predict(net, img, a.device)
        if row["view"] == "A2C":  # v3's view gate (infer.py): RV / RA only on A4C / A5C
            m["rv"][:] = 0
            m["ra"][:] = 0
        np.savez_compressed(f, **m)
        n += 1
    print(f"LOCALISER_DONE new {n}, total {len(os.listdir(out))}")


if __name__ == "__main__":
    main()
