"""Read via the official API; decode complete MP4s; validate action provenance."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics

import av
import numpy as np
from PIL import Image

from .core import CAMERAS, TEST_MARKER, command_vector
from .writer import atomic_json


def inspect(root, *, all_frames=False, export_preview=False, require_trainable=False,
            _allow_unfinalized=False):
    """Validate data; the private override is only for an offline recovery copy."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(root).resolve()
    manifest = json.loads((root / "capture/session.json").read_text())
    # Remove an older success report before beginning a new inspection.
    (root / "capture/quality.json").unlink(missing_ok=True)
    if manifest["source"] not in ("synthetic", "camera-only", "teleop"):
        raise ValueError("Unknown capture source")
    if manifest["trainable"] != (manifest["source"] == "teleop"):
        raise ValueError("Capture source and training label disagree")
    if require_trainable and not manifest["trainable"]:
        raise ValueError("Synthetic/camera-only data must not be used for training")
    all_frames = all_frames or require_trainable
    if not manifest["finalized"] and not _allow_unfinalized:
        raise ValueError("Session is incomplete; do not train or automatically resume")
    ds = LeRobotDataset(manifest["repo_id"], root=root, video_backend="pyav")
    assert ds.meta.info["codebase_version"] == "v3.0"
    assert ds.fps == manifest["config"]["fps"]
    cfg = manifest["config"]
    if manifest["trainable"] and any(str(c.get("physical_role", "")).strip().lower()
                                     in ("", "unassigned", "unknown") for c in cfg["cameras"].values()):
        raise ValueError("Real collection needs confirmed camera roles")
    videos = {}
    episodes = []
    for ep in range(ds.num_episodes):
        meta = ds.meta.episodes[ep]
        start, end = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        report = json.loads((root / f"capture/episode_{ep:06d}.json").read_text())
        timing = [json.loads(line) for line in (root / f"capture/episode_{ep:06d}.jsonl").read_text().splitlines()]
        if report["trainable"] != manifest["trainable"]:
            raise ValueError(f"Episode {ep} has inconsistent training label")
        if manifest["trainable"] and not report["success"]:
            raise ValueError(f"Episode {ep} lacks an explicit success mark")
        assert len(timing) == end - start == report["frames"]
        assert all(abs(b["tick_host_ns"] - a["tick_host_ns"] - round(1e9 / ds.fps)) <= 1
                   for a, b in zip(timing, timing[1:])), "Irregular capture sampling timeline"
        assert all(timing[i]["tick_host_ns"] < timing[i+1]["tick_host_ns"] for i in range(len(timing)-1))
        indices = range(start, end) if all_frames else sorted(set([start, end - 1, *range(start, end, 30)]))
        for idx in indices:
            item = ds[idx]
            assert item["episode_index"].item() == ep
            assert abs(item["timestamp"].item() - (idx-start)/ds.fps) < 1e-4
            assert item["observation.state"].shape == (7,) and item["action"].shape == (7,)
            assert np.isfinite(item["observation.state"].numpy()).all()
            assert np.isfinite(item["action"].numpy()).all()
            sent = timing[idx-start]["events"]["action"]
            expected = command_vector(sent["sdk_joint_int"], sent["sdk_gripper_um"])
            np.testing.assert_allclose(item["action"].numpy(), expected, atol=1e-7, rtol=0)
            for key in CAMERAS:
                image = item[f"observation.images.{key}"]
                assert image.shape == (3,cfg["height"],cfg["width"])
                if manifest["source"] == "synthetic" and idx == start:
                    # Known RGB stripes detect a BGR/RGB swap after H.264 roundtrip.
                    for channel in range(3):
                        pixel = image[:, cfg["height"]//2, (2*channel+1)*cfg["width"]//6]
                        assert pixel[channel] > 0.5
                        assert max(pixel[j] for j in range(3) if j != channel) < 0.25
            if manifest["source"] != "teleop":
                assert TEST_MARKER in item["task"]
            if export_preview and idx == start:
                for key in CAMERAS:
                    array = (item[f"observation.images.{key}"].permute(1,2,0).numpy()*255).round().astype(np.uint8)
                    Image.fromarray(array).save(root / f"capture/preview_{ep:06d}_{key}.png")
        for key in CAMERAS:
            video = root / ds.meta.get_video_file_path(ep, f"observation.images.{key}")
            entry = videos.setdefault(str(video), {"expected_frames": 0})
            entry["expected_frames"] += end-start
        skews = [t["camera_skew_ms"] for t in timing]
        repeats = {k: sum(t["duplicate_camera_frames"][k] for t in timing) for k in CAMERAS}
        skipped = {k: sum(max(0, b["events"][k]["index"] - a["events"][k]["index"] - 1)
                          for a,b in zip(timing, timing[1:])) for k in CAMERAS}
        assert max(skews) <= cfg["max_camera_skew_ms"]
        assert all(n/len(timing) <= cfg["max_duplicate_fraction"] for n in repeats.values())
        for t in timing:
            for key, age in t["ages_ms"].items():
                limit = cfg["max_camera_age_ms"] if key in CAMERAS else cfg[f"max_{key}_age_ms"]
                assert 0 <= age + t["events"][key].get("source_age_ms", 0) <= limit
        episodes.append(dict(index=ep, frames=end-start, seconds=(end-start)/ds.fps,
                             max_camera_skew_ms=max(skews), mean_camera_skew_ms=statistics.mean(skews),
                             repeated_camera_frames=repeats, sampled_index_gaps=skipped,
                             diagnostics=report["diagnostics"], success=report["success"]))
    for filename, video in videos.items():
        with av.open(filename) as container:
            stream = container.streams.video[0]
            video.update(codec=stream.codec_context.name, width=stream.width, height=stream.height,
                         fps=float(stream.average_rate), decoded_frames=sum(1 for _ in container.decode(video=0)),
                         bytes=Path(filename).stat().st_size)
        assert video["codec"] == "h264"
        assert (video["width"],video["height"]) == (cfg["width"],cfg["height"])
        assert video["fps"] == ds.fps
        assert video["decoded_frames"] == video["expected_frames"]
    size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    report = dict(format="v3.0", source=manifest["source"], trainable=manifest["trainable"],
                  session_finalized=manifest["finalized"],
                  episodes=episodes, total_frames=len(ds), videos=videos,
                  total_bytes=size, all_frames_read=all_frames,
                  stats_keys={k: sorted(v) for k,v in ds.meta.stats.items()})
    atomic_json(root / "capture/quality.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--all-frames", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--require-trainable", action="store_true", help="Reject test data and check every real frame")
    args = p.parse_args()
    print(json.dumps(inspect(args.root, all_frames=args.all_frames, export_preview=args.preview,
                             require_trainable=args.require_trainable), indent=2))


if __name__ == "__main__":
    main()
