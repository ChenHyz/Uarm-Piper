"""Validate an offline copy of a sealed dataset missing its clean-exit marker."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

from .inspect import inspect
from .writer import PINNED_VERSION, atomic_json


@contextmanager
def dataset_lock(root):
    path = root.parent / (root.name + ".capture.lock")
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Dataset is still in use by a Writer: {root}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def snapshot(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Recovery does not follow symlinks: {path}")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            result[str(path.relative_to(root))] = digest.hexdigest()
    return result


def recover(source, output):
    if not __debug__:
        raise RuntimeError("Recovery validation must not run with Python -O")
    if importlib.metadata.version("lerobot") != PINNED_VERSION:
        raise RuntimeError(f"Recovery requires lerobot=={PINNED_VERSION}")
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Recovery output must be a separate, non-nested dataset directory")
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"Recovery never overwrites an existing directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with dataset_lock(source), dataset_lock(output):
        manifest = json.loads((source / "capture/session.json").read_text())
        if manifest.get("finalized") is not False:
            raise ValueError("Source does not have an unclean marker; use normal inspection/resume")
        if (source / "capture/pending.jsonl").exists() or any((source / "images").rglob("*.png")):
            raise ValueError("Uncommitted frames exist; automatic recovery is refused")
        info = json.loads((source / "meta/info.json").read_text())
        count = info["total_episodes"]
        if info["codebase_version"] != "v3.0" or count < 1:
            raise ValueError("A nonempty committed v3 dataset is required")
        expected = {f"episode_{ep:06d}.json" for ep in range(count)}
        actual = {p.name for p in (source / "capture").glob("episode_*.json")}
        if expected != actual:
            raise ValueError("Committed episode metadata and capture records disagree")
        before = snapshot(source)
        shutil.copytree(source, output)
        # The normal CLI still rejects unclean datasets. Only this locked copy
        # gets the private validation override; no marker is changed beforehand.
        report = inspect(output, all_frames=True, _allow_unfinalized=True)
        if len(report["episodes"]) != count or report["total_frames"] != info["total_frames"]:
            raise ValueError("Official Reader counts do not match dataset metadata")
        if snapshot(source) != before:
            raise RuntimeError("Source changed during validation; output remains unclean")
        after = snapshot(output)
        core = {k: v for k, v in before.items() if k.split("/", 1)[0] in ("data", "meta", "videos")}
        if any(after.get(k) != digest for k, digest in core.items()):
            raise RuntimeError("Copied data, metadata or video content changed; recovery refused")
        recovery = {
            "source": str(source), "output": str(output),
            "verified_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "verified_episodes": count, "verified_frames": report["total_frames"],
            "source_finalized": False, "source_unchanged": True,
            "core_files_unchanged": True, "source_sha256": before,
            "method": "locked copy; official full-frame Reader; action/timing checks; complete video decode",
        }
        side = output / "capture"
        atomic_json(side / "recovery.json", recovery)
        report["session_finalized"] = True
        atomic_json(side / "quality.json", report)
        manifest["finalized"] = True
        manifest["recovered_from"] = str(source)
        # This is the last commit, only after all validation and provenance writes.
        atomic_json(side / "session.json", manifest)
        return recovery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = recover(args.source, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("验证通过，原目录保留未变。请使用恢复目录作为 --root 继续录制，并加 --resume。")


if __name__ == "__main__":
    main()
