"""Distributed launch must publish job code without local secrets.

`python -m app.main_distributed` reads `folder` from the training config and
copies the working tree into `<folder>/code` before submitting the job.
Environment files, local tables, and symlink targets have to stay out of that
folder. The published source file still has to be there.
"""

import os
import signal
import subprocess
import tempfile
import threading
import unittest
import warnings
from pathlib import Path

import yaml

from app import main_distributed

PUBLISHED_SOURCE = "PUBLISHED_SOURCE_MARKER"
SECRET_MARKERS = (
    "PLACEHOLDER_ENV_MARKER",
    "PLACEHOLDER_ENV_LOCAL_MARKER",
    "PLACEHOLDER_CSV_MARKER",
    "PLACEHOLDER_PARQUET_MARKER",
    "PLACEHOLDER_LINKED_ENV_MARKER",
    "PLACEHOLDER_LINKED_CSV_MARKER",
    "PLACEHOLDER_LINKED_DIR_MARKER",
    "PLACEHOLDER_DATA_CSV_MARKER",
    "PLACEHOLDER_DEMOS_CSV_MARKER",
)


class DistributedLaunchCodeCopyTest(unittest.TestCase):
    def setUp(self):
        self._old_cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.work = root / "work"
        self.outside = root / "outside"
        self.checkpoint = root / "checkpoints" / "run"
        self.work.mkdir()
        self.outside.mkdir()
        self._build_working_tree()
        self.config_path = root / "pretrain.yaml"
        self.config_path.write_text(
            yaml.safe_dump(
                {
                    "app": "vjepa",
                    "nodes": 1,
                    "tasks_per_node": 1,
                    "cpus_per_task": 1,
                    "mem_per_gpu": "1G",
                    "folder": str(self.checkpoint),
                    "meta": {"load_checkpoint": False},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        _kill_descendants(os.getpid())
        os.chdir(self._old_cwd)
        self._tmp.cleanup()

    def test_documented_launch_publishes_code_without_local_secrets(self):
        error, observed = self._launch(batch=False)
        self._assert_checkpoint_is_safe(error, observed)

    def test_batch_launch_publishes_code_without_local_secrets(self):
        listing = self.config_path.parent / "batch.yaml"
        listing.write_text(yaml.safe_dump([str(self.config_path)]), encoding="utf-8")
        saved = self.config_path
        self.config_path = listing
        try:
            error, observed = self._launch(batch=True)
        finally:
            self.config_path = saved
        self._assert_checkpoint_is_safe(error, observed)

    def _launch(self, batch):
        argv = [
            "--fname",
            str(self.config_path),
            "--time",
            "1",
            "--account",
            "local",
            "--partition",
            "local",
            "--qos",
            "local",
        ]
        if batch:
            argv.append("--batch-launch")
        main_distributed.args = main_distributed.parser.parse_args(argv)
        observed = []
        stop = threading.Event()
        watcher = threading.Thread(target=_watch_leaks, args=(self.checkpoint, observed, stop), daemon=True)
        watcher.start()
        os.chdir(self.work)
        error = None
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ResourceWarning)
                main_distributed.launch()
        except Exception as exc:
            error = exc
        finally:
            stop.set()
            watcher.join()
            _kill_descendants(os.getpid())
            os.chdir(self._old_cwd)
        return error, observed

    def _assert_checkpoint_is_safe(self, error, observed):
        code = self.checkpoint / "code"
        files, links = _scan(self.checkpoint)
        published = [path for path in files if _contains(path, PUBLISHED_SOURCE) and _is_under(path, code)]
        leaked = []
        for path in files:
            mode = oct(path.stat().st_mode & 0o777)
            for marker in SECRET_MARKERS:
                if _contains(path, marker):
                    leaked.append(f"{mode} {path} contains {marker}")
        detail = f"launch error: {error!r}" if error is not None else "launch returned"
        self.assertTrue(code.is_dir(), f"checkpoint code directory was not created; {detail}")
        self.assertTrue(published, f"published source was not copied into {code}; {detail}")
        problems = []
        reported = []
        seen = set()
        for line in [*leaked, *observed]:
            marker = next((item for item in SECRET_MARKERS if item in line), line)
            if marker in seen:
                continue
            seen.add(marker)
            reported.append(line)
        if reported:
            problems.append("local secrets copied into the checkpoint folder:\n" + "\n".join(reported))
        if links:
            rendered = "\n".join(f"{path} -> {os.readlink(path)}" for path in links)
            problems.append("symlinks copied into the checkpoint folder:\n" + rendered)
        self.assertFalse(problems, f"{detail}\n" + "\n".join(problems))

    def _build_working_tree(self):
        package = self.work / "pkg"
        package.mkdir()
        (package / "model.py").write_text(f"def model():\n    return {PUBLISHED_SOURCE!r}\n", encoding="utf-8")
        (self.work / ".gitignore").write_text(
            "\n".join(
                [
                    ".env",
                    ".env.*",
                    "!.env.example",
                    "data/csv/",
                    "*.parquet",
                    "*.csv",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        _commit(self.work, ["pkg/model.py", ".gitignore"])

        _write(self.work / ".env", "PLACEHOLDER_ENV_MARKER\n")
        _write(self.work / ".env.local", "PLACEHOLDER_ENV_LOCAL_MARKER\n")
        _write(self.work / "cohort.csv", "synthetic_id,value\nPLACEHOLDER_CSV_MARKER\n")
        _write(self.work / "cohort.parquet", "PLACEHOLDER_PARQUET_MARKER\n")
        _write(self.work / "demos" / "table.csv", "synthetic_id,value\nPLACEHOLDER_DEMOS_CSV_MARKER\n")

        env_target = self.outside / "env_target"
        _write(env_target, "PLACEHOLDER_LINKED_ENV_MARKER\n")
        (self.work / ".env.linked").symlink_to(env_target)

        linked_csv = self.outside / "rel_cohort.csv"
        _write(linked_csv, "synthetic_id,value\nPLACEHOLDER_LINKED_CSV_MARKER\n")
        (self.work / "linked_cohort.csv").symlink_to(Path("..") / "outside" / "rel_cohort.csv")

        clinical = self.outside / "clinical"
        clinical.mkdir()
        _write(clinical / "export.csv", "synthetic_id,value\nPLACEHOLDER_LINKED_DIR_MARKER\n")
        data_csv = self.work / "data" / "csv"
        _write(data_csv / "table.csv", "synthetic_id,value\nPLACEHOLDER_DATA_CSV_MARKER\n")
        (self.work / "external_tables").symlink_to(clinical)

        ignored_paths = [
            ".env",
            ".env.local",
            ".env.linked",
            "cohort.csv",
            "cohort.parquet",
            "demos/table.csv",
            "linked_cohort.csv",
            "data/csv/table.csv",
        ]
        not_ignored = []
        for relative in ignored_paths:
            checked = subprocess.run(
                ["git", "check-ignore", "-q", "--", relative],
                cwd=self.work,
                check=False,
            )
            if checked.returncode != 0:
                not_ignored.append(relative)
        self.assertEqual(not_ignored, [])


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o644)


def _commit(repo, paths):
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, env=env, capture_output=True)
    subprocess.run(["git", "add", "--", *paths], cwd=repo, check=True, env=env, capture_output=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-m", "publishable source"],
        cwd=repo,
        check=True,
        env=env,
        capture_output=True,
    )


def _watch_leaks(root, found, stop):
    while not stop.is_set():
        try:
            files, links = _scan(root)
        except OSError:
            continue
        for path in files:
            for marker in SECRET_MARKERS:
                try:
                    present = _contains(path, marker)
                except OSError:
                    present = False
                if present:
                    found.append(f"{path} contains {marker}")
        for path in links:
            try:
                found.append(f"symlink {path} -> {os.readlink(path)}")
            except OSError:
                found.append(f"symlink {path}")


def _scan(root):
    files = []
    links = []
    if not root.exists():
        return files, links
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in list(dirnames):
            path = Path(dirpath) / name
            if path.is_symlink():
                links.append(path)
                dirnames.remove(name)
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink():
                links.append(path)
            elif path.is_file():
                files.append(path)
    return files, links


def _contains(path, marker):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        data = os.read(fd, 1024 * 1024)
    finally:
        os.close(fd)
    return marker.encode("utf-8") in data


def _is_under(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _kill_descendants(pid):
    by_parent = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            raw = Path(f"/proc/{name}/stat").read_text(encoding="utf-8")
        except OSError:
            continue
        end = raw.rfind(")")
        fields = raw[end + 2 :].split()
        by_parent.setdefault(int(fields[1]), []).append(int(name))
    stack = list(by_parent.get(pid, []))
    while stack:
        child = stack.pop()
        stack.extend(by_parent.get(child, []))
        try:
            os.kill(child, signal.SIGKILL)
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()
