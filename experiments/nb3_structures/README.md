# Nano Banana 3 structures pilot (CAMUS)

Can Nano Banana 3 (Google `gemini-nano-banana-3`) segment the RADAR ontology cardiac structures well enough to teach a
model? Tested on public CAMUS test frames only (no MHI images). **Result (2026-12-11): no-go.** On the same 200 ED/ES
frames the lab model `structure_localiser_v3` reaches LV Dice 0.93 / EF error 5.9 points; the best Nano Banana 3 arm
LV 0.80, myocardium 0.60, LA 0.75 and an EF error of 27 points (it barely shrinks the LV from ED to ES).

| Step | Script |
|---|---|
| API calls (arms A-D, budget guard, resumable) | `run_pilot.py --cap <usd> --arms ABCD` |
| Lab model on the same frames (CPU) | `localiser_reference.py` |
| Scores, galleries | `score_pilot.py` |
| results.md, prompts.md | `report.py` |
| Summary chart, side-by-side panels | `figures.py` |
| NAS benchmark folder | `export_dataset.py` |

Shared: `common.py` (frames, pilot palette, prompts, decoder), `structures_v2.py` (every RADAR v2 view with its
structures, for arm D). Licence check and approvals: `LICENCE_AND_APPROVALS.md`. Tests:
`tests/experiments/test_nb3_structures.py`.

- Outputs: `/media/data1/datasets/DeepEcho/benchmarks/camus_structure_segmentation/` (scratch:
  `/volume/EchoJEPA/artifacts/radar/nb3_pilot_20261211/`).
- Notion: Inference Datasets, "CAMUS structure segmentation benchmark: Nano Banana 3 vs structure_localiser_v3 (v1,
  2026-12-11)", with one page per model.
- State: done, nothing running. Phase 2 (more views, MHI) not proposed. Open: actual Google spend vs the $90 cap
  (counted $80.05 at $0.05/call; token count suggests it may be higher).
