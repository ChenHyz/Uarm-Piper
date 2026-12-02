"""Move only the next uncommitted episode's drained image cache into quarantine."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
import uuid
from zoneinfo import ZoneInfo


def quarantine_uncommitted_cache(dataset, *, reason, diagnostics=None):
    root = Path(dataset.root).resolve()
    side = root / "capture"
    index = int(dataset.num_episodes)
    writer = getattr(dataset, "image_writer", None)
    if writer is not None:
        writer.wait_until_done()
    keys = sorted(set(dataset.meta.video_keys) | set(dataset.meta.image_keys))
    sources = []
    counts = {}
    base = root / "images"
    for key in keys:
        path = dataset._get_image_file_dir(index, key)
        resolved = path.resolve()
        if resolved != path.absolute() or not resolved.is_relative_to(base):
            raise RuntimeError(f"Refusing unsafe image-cache path: {path}")
        if path.is_dir():
            sources.append((path, Path("images") / key))
            counts[key] = len(list(path.glob("*.png")))
    pending = side / "pending.jsonl"
    if pending.is_symlink():
        raise RuntimeError(f"Refusing symlinked pending log: {pending}")
    if pending.exists():
        sources.append((pending, Path("timing.jsonl")))
    if not sources:
        return None
    rejected = side / "rejected"
    if rejected.resolve() != rejected.absolute():
        raise RuntimeError(f"Refusing symlinked quarantine: {rejected}")
    ident = f"episode_{index:06d}_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    destination = rejected / ident
    destination.mkdir(parents=True, exist_ok=False)
    info = {
        "episode_index": index, "committed": False, "reason": str(reason),
        "archived_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "camera_png_counts": counts, "diagnostics": diagnostics or {},
        "state": "moving", "moved": [],
    }
    def write_info():
        path = destination / "rejection.json"
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        os.replace(temp, path)
    write_info()
    try:
        for source, relative in sources:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            info["moved"].append(str(source.relative_to(root)))
            write_info()
    except BaseException:
        info["state"] = "incomplete"
        write_info()
        raise
    info["state"] = "quarantined"
    write_info()
    return str(destination.relative_to(root))
