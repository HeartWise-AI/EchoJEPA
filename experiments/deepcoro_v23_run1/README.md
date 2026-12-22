# DeepCORO v23, run 1: the exact code

v23 fine-tunes the EchoJEPA ViT-L encoder (12 blocks) on coronary angiograms, with heads for artery segments, stenosis,
occlusion and pressure indices. The run started on 2026-12-17 from a snapshot folder that was in no repository. This is
a record of that run, not a library.

- `source/`: the 127 DeepCORO files exactly as they run.
- The other 49 files are `src/` of this repository at commit `9b12361f3234fe557aa0466e2c9a0607531f93e0`. 20 of them have changed on main
  since, so main is not the encoder code v23 uses.
- `snapshot_manifest.json`: written when the run started, with the SHA-256 of all 176 files.
- `rebuild.py`: puts the snapshot together again and checks every file against the manifest. It needs a full clone:

```bash
python experiments/deepcoro_v23_run1/rebuild.py /tmp/v23_source
```

The plan with the stopping rules, the settings and the launch script are in
[DeepCoro, experiments/jepa_v23_fullpass](https://github.com/HeartWise-AI/DeepCoro/tree/main/experiments/jepa_v23_fullpass)
(`prereg_v23.md`, `v23_overrides.json`, `launch_v23.sh`). Data, weights and predictions are not in git.
