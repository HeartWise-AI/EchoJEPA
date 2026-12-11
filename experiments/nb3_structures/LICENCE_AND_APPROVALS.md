# Nano Banana 3 structures pilot: data licence check and approvals

Written 2026-12-11 13:59 ET before the first API call.

## Data sent to the API

Only public CAMUS frames: official test split (50 patients, A2C and A4C, ED, ES and 2 frames between them; 400 frames),
plus 2 training-split frames (patient0002 A2C and A4C at ED) and their expert masks as few-shot examples (arm C).
PNG pixels only; no file names, no metadata. **No MHI or other patient images are sent** (Robert, 2026-12-11: sending
MHI echo needs a Law 25 privacy impact assessment, a written data agreement, Vertex AI under Google's healthcare terms,
de-identification and MHI ethics and privacy approval; none exists yet).

## Licence check

| Dataset | Licence / terms (read 2026-12-11) | Third-party API processing | Decision |
| --- | --- | --- | --- |
| CAMUS (CREATIS, Leclerc et al. 2019) | CC BY-NC-SA 4.0 + "free to use strictly only non-commercial scientific research purposes" + mandatory citation (`database_nifti/LICENSE_TERMS.md`) | Not restricted; non-commercial research use with attribution | **Use** (research pilot, cite Leclerc et al., IEEE TMI 2019, doi:10.1109/TMI.2019.2900516) |
| EchoNet-Dynamic and other Stanford sets | Stanford research-use agreement | Not confirmed in writing | **Not sent** |
| TED, CETUS, syntheticCAMUS | CC BY-NC-SA 4.0 (same CREATIS terms) | Not needed for this pilot | Not sent |

The Gemini API key is on a billing-enabled (paid) tier (Robert, 2026-12-11), so inputs are not used to improve Google's products.

## Budget

Cap approved by Robert on 2026-12-11: **$75** for the full plan (1,400 calls; arms A, B, C). Each call is counted at
$0.05 (coronary pilot: about $0.045); the script stops at the cap. Calls and token usage are logged in `calls.log`.
Shared key: `~/.nanobanana3_key` (Robert's $2,000 total; the DeepCoro ARCADE pilot uses the same key).

## Arm D (Phase 2 structure set) — 2026-12-11 14:50 ET

- Robert, 2026-12-11 (session): "Please run and benchmark it" after the extended structure table (structures_v2.py) was
  shown. Arm D = structures_v2 prompts on the 200 CAMUS test ED/ES frames, 1 run, 200 calls (~$10).
- Cap raised from $75 to $90 for the whole pilot output folder (the runner counts every call in calls.log).
- Same data rules: CAMUS public frames only; no MHI, no EchoNet / Stanford data.
