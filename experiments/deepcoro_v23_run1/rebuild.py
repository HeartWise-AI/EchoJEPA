"""Rebuild the folder DeepCORO v23 run 1 executes: python rebuild.py OUTPUT_FOLDER"""
import hashlib
import json
import pathlib
import subprocess
import sys

COMMIT = "9b12361f3234fe557aa0466e2c9a0607531f93e0"  # the src/ v23 uses
here, out = pathlib.Path(__file__).resolve().parent, pathlib.Path(sys.argv[1])
files = json.loads((here / "snapshot_manifest.json").read_text())["files"]
for name, want in files.items():
    if name.startswith("echojepa/"):
        path = f"{COMMIT}:{name.removeprefix('echojepa/')}"
        data = subprocess.run(["git", "-C", here, "show", path], check=True, capture_output=True).stdout
    else:
        data = (here / "source" / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != want:
        sys.exit(f"{name} is not the file the run used")
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_bytes(data)
print(f"{len(files)} files rebuilt in {out}, all identical to the run")
