# Structure masks as an extra RADAR training signal

The report caption stays the only text RADAR aligns to. Masks of the apical chambers, from the DeepEcho
structure segmenter, are added as a second signal that tells each structure query **where** to look; the caption
still tells it **what** to say. Nothing from the masks enters a caption.

## Masks

- Segmenter: `structure_localiser_v3` (ResNet50 U-Net; HeartWise-AI/DicomVideoProcessing,
  `pipelines/echo_deepecho/structure_masks`). Masks on every frame of apical B-mode clips (A2C, A3C, A4C, A5C and their
  zoom / LV-focused variants), with per-structure QC.
- RADAR structures fed: `lv` (the LV epicardium mask: cavity and myocardium), `la` (A2C, A4C), `rv` and `ra` (A4C, A5C).
  Other structures get no mask.
- Validation against the report (11-30): LV fractional area change from the masks vs report visual EF, r 0.57 (A4C)
  to 0.66 (A4C + A2C), AUROC 0.92-0.94 for EF < 40; LA:LV area vs LAVI r 0.51. The masks follow the anatomy; the RV
  mask is a location, not a function measure (RV FAC vs TAPSE r 0.06).

## Mask cache

`evals/radar_frozen/build_mask_cache.py` pools the masks onto the token grid of an existing token cache, with the
cache's own frame sampling and crop (read from its `meta.json`): per clip, [T * H * W, 4] coverage (fraction of each
token's patch, over its tubelet) and `qc_<structure>` flags. Its provenance pins the token cache's index digest;
training refuses a mask cache built from another token cache.

```bash
python -m evals.radar_frozen.build_mask_cache --token-cache <cache_dir> \
    --mask-run /media/data1/datasets/DeepEcho/structure_masks_apical/v3 \
    --clip-map /media/data1/datasets/DeepEcho/structure_masks_apical/v3/private/clip_list.parquet \
    --tables /media/data1/datasets/DeepEcho/structure_masks_apical/v3/tables_phasefix \
    --out <mask_cache_dir> --workers 32
```

On a 400-clip sample (16 frames at step 2, 224 px centre crop, ViT-B 8 x 14 x 14 grid), the median number of the 196
tokens per tubelet at least half covered: LV 26-34, LA 9-10, RV 6, RA 5-6.

## The three options (each off by default)

```yaml
data:
  masks: {cache_dir: <mask_cache_dir>}
model:
  masks: {prior: false, tokens: false}     # options 2 and 3
loss:
  mask_attention_weight: 0.1               # option 1 (0: off)
```

1. **Attention supervision** (`loss.mask_attention_weight`). For each (study, structure) whose bag holds a clip with
   its mask, the KL divergence from the mask's coverage to the structure query's last-block attention (head mean),
   both restricted to the masked clips' tokens. It shapes where the query looks inside those clips; how much weight
   it gives them against other clips and stills is left to the caption loss. No new parameters, and the masks are
   **not needed at evaluation**. Logged per step as `mask: {rows, kl, inside}` (`inside`: the share of attention on
   tokens at least half covered).
2. **Mask attention prior** (`model.masks.prior`). Each structure adds `scale_s * log(coverage + 0.01)` to the
   logits of its masked clip tokens, normalised per clip like the still heat-map bias; `scale_s` starts at zero,
   so training starts from the run without masks. Masks are an input: evaluation needs them.
3. **Mask-pooled tokens** (`model.masks.tokens`). Per (clip, structure) with a mask, one extra key: the
   coverage-weighted mean of the clip's tokens plus a learned per-structure marker, visible to that structure only.
   Masks are an input: evaluation needs them.

Suggested order: A1 baseline vs A1 + option 1 (weight 0.1) on the same bags; then option 2; option 3 last. Compare
the LV / LA / RV / RA retrieval and probe metrics and the `inside` share.

Not yet done: the evaluation scripts (`zero_shot_eval.py`, `val_monitor.py`, `eval_heads.py`) do not read
`data.masks`, so options 2 and 3 can be trained but not yet evaluated; option 1 evaluates as is.
