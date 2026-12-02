"""Bounded IPC to an isolated official LeRobot writer; no hardware imports."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import queue
import shutil
import subprocess
import sys
import threading
import tempfile
import time
import traceback
import uuid

from .core import CAMERAS, NAMES, TEST_MARKER
from .cache import quarantine_uncommitted_cache

PINNED_VERSION = "0.4.3"


def features(config):
    result = {key: {"dtype": "float32", "shape": (7,), "names": NAMES}
              for key in ("observation.state", "action")}
    result.update({f"observation.images.{key}": {
        "dtype": "video", "shape": (config["height"], config["width"], 3),
        "names": ["height", "width", "channels"]} for key in CAMERAS})
    return result


class WriterProcess:
    """Control threads never call this class. The sampler uses only put_nowait."""
    def __init__(self, python, root, repo_id, source, config, *, resume=False):
        command = [str(python), "-m", "piper_teleop.data_collect.lerobot_v3.writer",
                   "--root", str(root), "--repo-id", repo_id, "--source", source,
                   "--config-json", json.dumps(config)]
        if resume:
            command.append("--resume")
        # Terminal Ctrl+C must reach the recorder, which stops robot control and
        # then finalizes us over IPC. It must not interrupt both processes at once.
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        cwd=Path(__file__).resolve().parents[3], start_new_session=True)
        self.queue = queue.Queue(config["writer_queue_size"])
        self.condition = threading.Condition()
        self.responses = {}
        self.error = None
        self.queue_peak = 0
        self.sender = threading.Thread(target=self._send, daemon=True)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.sender.start()
        self.reader.start()
        try:
            ready = self.wait("ready", 120)
            self.num_episodes = int(ready["episodes"])
            self.run_id = ready["run_id"]
        except BaseException:
            self.process.terminate()
            self.process.wait(timeout=10)
            raise

    def _send(self):
        try:
            while True:
                message = self.queue.get()
                if message is None:
                    return
                pickle.dump(message, self.process.stdin, protocol=4)
                self.process.stdin.flush()
        except Exception as exc:
            self._fail(f"Writer IPC: {exc}")

    def _read(self):
        try:
            for line in self.process.stdout:
                result = json.loads(line)
                with self.condition:
                    if "error" in result:
                        self.error = result["error"]
                    self.responses[result["id"]] = result
                    self.condition.notify_all()
        except Exception as exc:
            self._fail(f"Writer response: {exc}")
        finally:
            with self.condition:
                self.condition.notify_all()

    def _fail(self, message):
        with self.condition:
            self.error = str(message)
            self.condition.notify_all()

    def check(self):
        if self.error:
            raise RuntimeError(self.error)
        if self.process.poll() is not None:
            raise RuntimeError(f"Writer exited with {self.process.returncode}")

    def submit(self, operation, **data):
        self.check()
        ident = uuid.uuid4().hex
        try:
            self.queue.put_nowait(dict(op=operation, id=ident, **data))
            self.queue_peak = max(self.queue_peak, self.queue.qsize())
        except queue.Full:
            self._fail("Writer queue overflow: episode invalid; reduce load before recording again")
            raise RuntimeError(self.error)
        return ident

    def wait(self, ident, timeout=120):
        deadline = time.monotonic() + timeout
        with self.condition:
            while ident not in self.responses:
                if self.error:
                    raise RuntimeError(self.error)
                if self.process.poll() is not None:
                    raise RuntimeError(f"Writer exited with {self.process.returncode}")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"Writer did not acknowledge {ident}")
                self.condition.wait(min(left, 0.2))
            reply = self.responses.pop(ident)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def call(self, operation, **data):
        result = self.wait(self.submit(operation, **data))
        if operation == "save":
            self.num_episodes = int(result["episode"]) + 1
        return result

    def close(self):
        try:
            if self.error or self.process.poll() is not None:
                # EOF aborts the pending episode; it never saves an incomplete episode.
                self.process.terminate()
            else:
                self.call("finalize")
        finally:
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass
            self.sender.join(timeout=1)
            self.reader.join(timeout=1)
            for stream in (self.process.stdin, self.process.stdout):
                stream.close()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)



def open_resume_dataset(repo_id, root, config):
    """Open a committed dataset, including a clean session with no saved episodes.

    0.4.3's Reader expects task/episode parquet files even for an empty dataset.
    Use its official factory to initialize an empty recording object separately,
    then attach it to the validated existing root without rewriting its files.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import load_info

    info = load_info(root)
    if info["total_episodes"] != 0:
        return LeRobotDataset(repo_id, root=root, video_backend="pyav", vcodec="h264")
    if info["total_frames"] != 0 or info["total_tasks"] != 0:
        raise RuntimeError("Empty resume refused: nonzero frame/task counts")
    if info["codebase_version"] != "v3.0" or info["fps"] != config["fps"]:
        raise RuntimeError("Empty resume refused: format/FPS mismatch")
    for section in ("data", "videos", "meta/episodes"):
        if any(p.is_file() or p.is_symlink() for p in (root / section).rglob("*")):
            raise RuntimeError(f"Empty resume refused: unexpected committed files in {section}")
    for relative in ("meta/tasks.parquet", "meta/stats.json"):
        if (root / relative).exists():
            raise RuntimeError(f"Empty resume refused: unexpected metadata {relative}")
    if any((root / "capture").glob("episode_*.json*")):
        raise RuntimeError("Empty resume refused: committed capture records exist")
    # No images, parquet or video files are created in this temporary root.
    # The original directory and all rejected/run records stay in place.
    with tempfile.TemporaryDirectory(prefix="piper-empty-resume-") as temporary:
        dataset = LeRobotDataset.create(
            repo_id, config["fps"], features(config), root=Path(temporary) / "dataset",
            robot_type="piper_single", use_videos=True, video_backend="pyav", vcodec="h264")
        for key in ("robot_type", "data_path", "video_path", "features"):
            if info[key] != dataset.meta.info[key]:
                raise RuntimeError(f"Empty resume refused: schema mismatch: {key}")
        dataset.root = root
        dataset.meta.root = root
        dataset.meta.info = info
    return dataset


def worker(args):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if importlib.metadata.version("lerobot") != PINNED_VERSION:
        raise RuntimeError(f"This adapter requires lerobot=={PINNED_VERSION}")
    protocol_out = sys.stdout
    sys.stdout = sys.stderr  # Background library threads must never write into IPC.
    with redirect_stdout(sys.stderr):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    config = json.loads(args.config_json)
    root = Path(args.root).expanduser().resolve()
    side = root / "capture"
    manifest_path = side / "session.json"
    lock_path = root.parent / (root.name + ".capture.lock")
    root.parent.mkdir(parents=True, exist_ok=True)
    # OS releases flock on process death; no stale-lock deletion is necessary.
    import fcntl
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = {"source": args.source, "repo_id": args.repo_id, "config": config,
                "lerobot_version": PINNED_VERSION, "format": "v3.0", "finalized": False,
                "trainable": args.source == "teleop", "test_marker": None if args.source == "teleop" else TEST_MARKER,
                "action_definition": "last completely sent JointCtrl + GripperCtrl at or before tick; absolute rad/m",
                "alignment": "past-only zero-order hold; host monotonic timestamps; software sync only",
                "state_definition": "actual follower feedback, six radians plus gripper meters"}
    run_id = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    manifest["capture_run_id"] = run_id
    run_side = side / "runs" / run_id
    dataset = None
    timing = None
    count = 0
    image_queue_peak = 0
    try:
        with redirect_stdout(sys.stderr):
            if args.resume:
                previous = json.loads(manifest_path.read_text())
                if not previous["finalized"]:
                    raise RuntimeError("Unclean session: inspect/recover a copy; automatic append is refused")
                for key in ("source", "repo_id", "config", "lerobot_version"):
                    if previous[key] != manifest[key]:
                        raise RuntimeError(f"Resume configuration mismatch: {key}")
                manifest = {**previous, **manifest}
                dataset = open_resume_dataset(args.repo_id, root, config)
                for key, expected in features(config).items():
                    actual = dataset.features.get(key, {})
                    if (actual.get("dtype") != expected["dtype"]
                            or tuple(actual.get("shape", ())) != expected["shape"]
                            or actual.get("names") != expected["names"]):
                        raise RuntimeError(f"Resume schema mismatch: {key}")
                dataset.episode_buffer = dataset.create_episode_buffer()
                dataset.start_image_writer(num_threads=config["image_writer_threads"])
            else:
                dataset = LeRobotDataset.create(args.repo_id, config["fps"], features(config), root=root,
                                                robot_type="piper_single", use_videos=True,
                                                video_backend="pyav", vcodec="h264",
                                                image_writer_threads=config["image_writer_threads"])
        side.mkdir(exist_ok=True)
        atomic_json(manifest_path, manifest)
        run_side.mkdir(parents=True, exist_ok=False)
        atomic_json(run_side / "session.json", manifest)
        stale_cache = quarantine_uncommitted_cache(dataset, reason="resume_stale_cache")
        if stale_cache:
            print(f"[缓存隔离] {stale_cache}", file=sys.stderr, flush=True)
        print(json.dumps({"id": "ready", "episodes": dataset.num_episodes, "run_id": run_id}),
              file=protocol_out, flush=True)
        while True:
            try:
                message = pickle.load(sys.stdin.buffer)
            except EOFError:
                raise RuntimeError("IPC closed before finalize; pending episode is invalid")
            ident, operation = message["id"], message["op"]
            result = {}
            with redirect_stdout(sys.stderr):
                if operation == "frame":
                    if timing is None:
                        timing = (side / "pending.jsonl").open("w")
                    # The official thread pool queue is unbounded by default. Enforce
                    # a cap before submitting the next pair; no silent memory growth.
                    pending = dataset.image_writer.queue.qsize()
                    if pending + len(CAMERAS) > config["writer_queue_size"] * len(CAMERAS):
                        raise RuntimeError("Official image writer backlog limit exceeded; episode invalid")
                    dataset.add_frame(message["frame"])
                    image_queue_peak = max(image_queue_peak, dataset.image_writer.queue.qsize())
                    message["timing"]["capture_run_id"] = run_id
                    timing.write(json.dumps(message["timing"]) + "\n")
                    count += 1
                    continue
                elif operation in ("save", "discard"):
                    if timing is not None:
                        timing.close()
                        timing = None
                    episode = dataset.num_episodes
                    if operation == "save":
                        if count < 2:
                            raise RuntimeError("Cannot save fewer than two frames")
                        if args.source == "teleop" and not message.get("success"):
                            raise RuntimeError("Real training episodes require an explicit success mark")
                        dataset.image_writer.wait_until_done()
                        # Upstream write_image logs errors instead of raising them.
                        # Check every temporary image before allowing a valid commit.
                        from PIL import Image
                        for key in dataset.meta.video_keys:
                            images = sorted(dataset._get_image_file_dir(episode, key).glob("*.png"))
                            if len(images) != count:
                                raise RuntimeError(f"{key}: missing temporary PNGs ({len(images)}/{count})")
                            for path in images:
                                with Image.open(path) as image:
                                    image.verify()
                        dataset.save_episode(parallel_encoding=False)
                        os.replace(side / "pending.jsonl", side / f"episode_{episode:06d}.jsonl")
                        atomic_json(side / f"episode_{episode:06d}.json", {
                            "episode_index": episode, "frames": count, "success": bool(message.get("success")),
                            "capture_run_id": run_id,
                            "trainable": args.source == "teleop", "diagnostics": dict(message.get("diagnostics", {}), image_queue_peak=image_queue_peak)})
                        result = {"episode": episode, "frames": count, "image_queue_peak": image_queue_peak}
                    else:
                        reason = message.get("reason") or "operator_discard"
                        diagnostics = dict(message.get("diagnostics", {}), capture_run_id=run_id)
                        quarantine = quarantine_uncommitted_cache(dataset, reason=reason, diagnostics=diagnostics)
                        dataset.clear_episode_buffer()
                        result = {"discarded_episode_index": episode, "discarded_frames": count,
                                  "reason": reason, "quarantine": quarantine}
                    count = 0
                    image_queue_peak = 0
                elif operation == "metadata":
                    metadata = dict(message["metadata"], capture_run_id=run_id)
                    previous_hardware = side / "hardware.json"
                    if previous_hardware.exists() and not (run_side / "hardware_previous.json").exists():
                        shutil.copy2(previous_hardware, run_side / "hardware_previous.json")
                    atomic_json(run_side / "hardware.json", metadata)
                    atomic_json(side / "hardware.json", metadata)
                elif operation == "finalize":
                    if count:
                        if timing:
                            timing.close()
                            timing = None
                        quarantine_uncommitted_cache(dataset, reason="exit_unsaved_episode",
                                                     diagnostics={"capture_run_id": run_id})
                        dataset.clear_episode_buffer()
                    dataset.finalize()
                    manifest["finalized"] = True
                    atomic_json(run_side / "session.json", manifest)
                    atomic_json(manifest_path, manifest)
                else:
                    raise RuntimeError(f"Unknown operation {operation}")
            print(json.dumps({"id": ident, **result}), file=protocol_out, flush=True)
            if operation == "finalize":
                return
    finally:
        if timing is not None:
            timing.close()
        if dataset is not None:
            with redirect_stdout(sys.stderr):
                dataset.finalize()
                dataset.stop_image_writer()
        lock.close()
        sys.stdout = protocol_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--resume", action="store_true")
    try:
        worker(parser.parse_args())
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"id": "error", "error": str(exc)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
