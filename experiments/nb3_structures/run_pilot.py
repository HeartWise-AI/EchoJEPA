# experiments/nb3_structures/run_pilot.py

"""Call Nano Banana 3 on CAMUS test frames (public data only). One frame in, one colour label map out.

Arms:
  A  view-conditioned ontology structures (A2C: LV, LA, MV; A4C: + RV, RA, TV, IAS), ED and ES, 2 runs;
  B  CAMUS 3-class map (LV cavity, LV myocardium, LA), ED, ES and 2 frames between them, 2 runs;
  C  arm B with 2 CAMUS training examples (image + colour mask) in the prompt, ED and ES, 1 run.

Resumable: one PNG + one JSON per call in <out>/calls/<arm>/. A budget guard counts every call at a conservative
$0.05 (the coronary pilot measured about $0.045) and stops at --cap. The key is read from ~/.nanobanana3_key and never
printed or logged.

    python experiments/nb3_structures/run_pilot.py --dry                  # job count and worst-case cost, no API call
    python experiments/nb3_structures/run_pilot.py --smoke 4 --cap 1      # 4 calls
    python experiments/nb3_structures/run_pilot.py --cap 75               # the pilot (approved cap required)
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import concurrent.futures as cf

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import structures_v2 as V2  # noqa: E402

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent"
PER_CALL = 0.05
FEWSHOT_PATIENTS = [("patient0002", "2CH"), ("patient0002", "4CH")]  # training split, used only as in-prompt examples


def png_b64(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def jobs_for(frames, arms):
    j = []
    edes = frames[frames.kind.isin(["ED", "ES"])]
    if "A" in arms:
        j += [("A", r, row) for r in (0, 1) for row in edes.to_dict("records")]
    if "B" in arms:
        j += [("B", r, row) for r in (0, 1) for row in frames.to_dict("records")]
    if "C" in arms:
        j += [("C", 0, row) for row in edes.to_dict("records")]
    if "D" in arms:  # Phase 2 structure set (structures_v2), run 2026-12-11 at Robert's request
        j += [("D", 0, row) for row in edes.to_dict("records")]
    return j


def fewshot_parts():
    parts = []
    for p, cam in FEWSHOT_PATIENTS:
        img, gt = C.frame_and_mask(dict(patient=p, cam=cam, kind="ED", index=0))
        parts += [{"text": f"Example input ({C.VIEW_NAME[C.view_of(cam)]} view):"},
                  {"inline_data": {"mime_type": "image/png", "data": png_b64(img)}},
                  {"text": "Its correct colour segmentation map:"},
                  {"inline_data": {"mime_type": "image/png", "data": png_b64(C.colour_mask(gt))}}]
    return parts + [{"text": "Now the new frame."}]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="ABC")
    ap.add_argument("--cap", type=float, help="Hard stop in USD (counted at $0.05 per call, this run's new calls + earlier calls).")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="Only the first N jobs.")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    frames = C.frames_table()
    jobs = jobs_for(frames, a.arms)
    if a.smoke:
        jobs = jobs[:a.smoke]
    out = C.OUT
    # every API call ever made is a line of calls.log (records deleted for a retry still cost money)
    done = sum(1 for _ in open(f"{out}/calls.log")) if os.path.exists(f"{out}/calls.log") else 0
    print(f"frames {len(frames)} (videos {frames[['patient', 'cam']].drop_duplicates().shape[0]}), jobs {len(jobs)}, "
          f"calls already made {done}, worst case ${len(jobs) * PER_CALL:.2f} at ${PER_CALL}/call", flush=True)
    if a.dry:
        return
    if a.cap is None:
        raise SystemExit("--cap is required (Robert approves the cap before the first batch)")
    os.makedirs(out, exist_ok=True)
    frames.to_csv(f"{out}/frames.csv", index=False)
    key = open(os.path.expanduser("~/.nanobanana3_key")).read().strip()
    few = fewshot_parts() if "C" in a.arms else []
    lock, state = threading.Lock(), {"new": 0}
    log = open(f"{out}/calls.log", "a")

    def call(arm, rep, row):
        d = f"{out}/calls/{arm}"
        os.makedirs(d, exist_ok=True)
        stem = f"{d}/{row['frame_id']}_r{rep}"
        if os.path.exists(stem + ".json"):
            return
        with lock:
            if (done + state["new"]) * PER_CALL >= a.cap:
                return
            state["new"] += 1
        img, _ = C.frame_and_mask(row)
        if arm == "D":
            structures = V2.VIEW_STRUCTURES[row["view"]]
            text = V2.prompt(row["view"], structures)
        else:
            structures = C.VIEW_STRUCTURES[row["view"]] if arm == "A" else C.CAMUS3
            text = C.prompt(row["view"], structures)
        parts = (few if arm == "C" else []) + [{"text": text},
                                              {"inline_data": {"mime_type": "image/png", "data": png_b64(img)}}]
        body = {"contents": [{"parts": parts}], "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
        meta = {"arm": arm, "rep": rep, "frame_id": row["frame_id"], "structures": structures}
        r = None
        for t in range(4):
            try:
                t0 = time.time()
                r = requests.post(URL, headers={"x-goog-api-key": key}, json=body, timeout=300)
                if r.status_code == 200:
                    break
                if r.status_code in (429, 500, 503) or (r.status_code == 400 and "token count" in r.text):
                    time.sleep(20 * (t + 1))  # 400 "input token count exceeds" was seen once for a normal frame (smoke test)
                    continue
                break
            except requests.RequestException:
                time.sleep(20)
        if r is None or r.status_code != 200:
            meta.update(http=getattr(r, "status_code", "failed_retries"), err=(r.text[:300] if r is not None else ""))
        else:
            j = r.json()
            meta.update(http=200, sec=round(time.time() - t0, 1), usage=j.get("usageMetadata"), image=False)
            try:
                for p in j["candidates"][0]["content"]["parts"]:
                    dd = p.get("inlineData") or p.get("inline_data")
                    if dd:
                        open(stem + ".png", "wb").write(base64.b64decode(dd["data"]))
                        meta["image"] = True
                    elif "text" in p:
                        meta["text"] = p["text"][:300]
            except (KeyError, IndexError):
                meta["raw"] = json.dumps(j)[:300]
        json.dump(meta, open(stem + ".json", "w"))
        with lock:
            log.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "arm": arm, "rep": rep, "frame": row["frame_id"],
                                  "http": meta["http"], "image": meta.get("image"), "usage": meta.get("usage")}) + "\n")
            log.flush()

    with cf.ThreadPoolExecutor(a.threads) as ex:
        for i, _ in enumerate(ex.map(lambda x: call(*x), jobs)):
            if i % 50 == 0:
                print(time.strftime("%H:%M:%S"), i, "jobs seen, new calls", state["new"], flush=True)
    total = done + state["new"]
    print(f"PILOT_DONE new calls {state['new']}, calls made {total}, counted spend ${total * PER_CALL:.2f} (cap ${a.cap})", flush=True)


if __name__ == "__main__":
    main()
