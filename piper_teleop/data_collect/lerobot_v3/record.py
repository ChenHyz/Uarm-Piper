"""RGB collection CLI. Defaults to synthetic; real motion requires --enable-motion and ARM."""
from __future__ import annotations

import argparse
import hashlib
import resource
import sys
import subprocess
import json
from pathlib import Path
import threading
import time
import numpy as np

from .core import Aligner, CAMERAS, CaptureFault, EventHub, TEST_MARKER, decode_rgb, load_config
from .sources import GeminiCameras, TeleopLoop, synthetic_events
from .writer import WriterProcess
from .progress import CaptureProgress


class Episode:
    def __init__(self, hub, config, writer, task, frames=None):
        self.hub, self.config, self.writer = hub, config, writer
        self.aligner = Aligner(hub, config, task)
        self.limit = frames
        self.stop = threading.Event()
        self.done = threading.Event()
        self.error = None
        self.success = False
        self.thread = threading.Thread(target=self._run, name="DatasetSampler", daemon=True)
        self.thread.start()

    def _run(self):
        period_ns = round(1e9 / self.config["fps"])
        due = time.monotonic_ns()
        try:
            while not self.stop.is_set():
                self.stop.wait(max(0, (due - time.monotonic_ns()) / 1e9))
                if self.stop.is_set():
                    break
                if time.monotonic_ns() - due > period_ns * 2:
                    raise CaptureFault("Sampler missed its schedule; episode invalid")
                tick = due - round(self.config["sample_delay_ms"] * 1e6)
                frame, timing = self.aligner.frame(tick)
                self.writer.submit("frame", frame=frame, timing=timing)
                if self.limit is not None and self.aligner.frames >= self.limit:
                    break
                due += period_ns
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.hub.idle()
            self.done.set()

    def finish(self, save, *, extra=None, discard_reason=None):
        save_requested = save
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise CaptureFault("Sampler did not stop")
        if save and not self.error:
            try:
                self.aligner.validate_episode()
            except CaptureFault as exc:
                self.error = str(exc)
        if self.error:
            save = False
        diagnostics = dict(frames=self.aligner.frames, repeated=self.aligner.duplicates,
                           writer_queue_peak=self.writer.queue_peak, error=self.error, **(extra or {}))
        result = self.writer.call("save" if save else "discard", success=self.success,
                                  diagnostics=diagnostics,
                                  reason=self.error or discard_reason or "operator_discard")
        if self.error and save_requested:
            raise CaptureFault(self.error)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic", "camera-only", "teleop"], default="synthetic")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--root", type=Path, required=True, help="New dataset directory, or existing with --resume")
    parser.add_argument("--repo-id", default="local/piper_rgb_v3")
    parser.add_argument("--writer-python", type=Path, default=Path(__file__).resolve().parents[3] / ".venv-lerobot/bin/python")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--episodes", type=int, default=1, help="Automatic test episodes; teleop uses keys")
    parser.add_argument("--task", default="Pick up the object and place it into the box.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--preflight-only", action="store_true", help="Check RGB profiles/FPS without a dataset or robot")
    parser.add_argument("--preview-dir", type=Path, help="Save labeled camera PNGs during --preflight-only")
    args = parser.parse_args()
    if args.preview_dir and not args.preflight_only:
        parser.error("--preview-dir requires --preflight-only")
    config = load_config(args.config)
    if not np.isfinite(args.seconds) or args.seconds <= 0 or args.episodes <= 0:
        parser.error("seconds and episodes must be positive")
    if args.mode != "teleop" and not args.preflight_only:
        if "synthetic_not_for_training" not in str(args.root).lower():
            parser.error("Test roots must contain SYNTHETIC_NOT_FOR_TRAINING to isolate synthetic labels")
    if args.mode == "teleop":
        if not sys.stdin.isatty():
            parser.error("Interactive onsite terminal required before any robot connection")
        if not args.enable_motion:
            parser.error("teleop requires --enable-motion and the original onsite ARM confirmation")
        if any(str(x.get("physical_role", "")).strip().lower() in ("", "unassigned", "unknown")
               for x in config["cameras"].values()):
            parser.error("Set each camera physical_role in your config before real collection")
    if args.preflight_only and args.mode != "camera-only":
        parser.error("--preflight-only requires --mode camera-only")
    if not args.preflight_only:
        if args.root.exists() and not args.resume:
            parser.error("Dataset root exists: use a new root or explicitly --resume")
        if not args.writer_python.is_file():
            parser.error("Writer Python is missing; install the isolated environment first")
    hub = EventHub()
    cameras = teleop = writer = episode = keys = None
    stop_sources = threading.Event()
    source_thread = None
    finished = []
    finish_thread = None
    progress = None
    started_at = time.monotonic()
    outcome = {"mode": args.mode, "saved_episodes": finished}
    try:
        metadata = {}
        if args.mode != "synthetic":
            cameras = GeminiCameras(hub, config)
            metadata = cameras.start()
            print("RGB preflight:", json.dumps(metadata, indent=2), flush=True)
        if args.preflight_only:
            if args.preview_dir:
                import cv2
                args.preview_dir.mkdir(parents=True, exist_ok=True)
                images = []
                with hub.lock:
                    events = {key: hub.events[key][-1] for key in CAMERAS}
                for key in CAMERAS:
                    rgb = decode_rgb(events[key], config["width"], config["height"])
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    label = key + " / " + config["cameras"][key]["serial_number"]
                    cv2.rectangle(bgr, (0, 0), (config["width"], 32), (0, 0, 0), -1)
                    cv2.putText(bgr, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    path = args.preview_dir / (key + ".png")
                    if not cv2.imwrite(str(path), bgr):
                        raise CaptureFault(f"Could not write {path}")
                    images.append(bgr)
                path = args.preview_dir / "camera_identity.png"
                if not cv2.imwrite(str(path), np.concatenate(images, axis=1)):
                    raise CaptureFault(f"Could not write {path}")
                print("Camera identity preview:", path.resolve(), flush=True)
            return
        writer = WriterProcess(args.writer_python, args.root, args.repo_id, args.mode, config, resume=args.resume)
        outcome["capture_run_id"] = writer.run_id
        if args.mode == "teleop":
            teleop = TeleopLoop(hub)
            teleop.start()
        else:
            def generate():
                index = 0
                deadline = time.monotonic()
                while not stop_sources.is_set():
                    synthetic_events(hub, config, index, robot_only=args.mode == "camera-only")
                    index += 1
                    deadline += 1 / config["fps"]
                    stop_sources.wait(max(0, deadline - time.monotonic()))
            source_thread = threading.Thread(target=generate, daemon=True)
            source_thread.start()
        repository = Path(__file__).resolve().parents[3]
        metadata["source_sha256"] = {
            str(f.relative_to(repository)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [*Path(__file__).parent.glob("*.py"), repository / "piper_teleop/piper_teleop_reviewed.py"]}
        if teleop:
            metadata["control_parameters"] = teleop.teleop.control_profile()
        metadata["git_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
        writer.call("metadata", metadata=metadata)
        # Fill causal history after writer imports/startup, before the first sample.
        time.sleep(max(0.2, config["sample_delay_ms"] / 1000 * 3))
        task = args.task if args.mode == "teleop" else f"{TEST_MARKER}: {args.task}"
        progress = CaptureProgress(writer.num_episodes, args.root.resolve(), config["fps"])
        if args.mode != "teleop":
            for _ in range(args.episodes):
                episode = Episode(hub, config, writer, task, frames=max(2, round(args.seconds * config["fps"])))
                progress.start()
                while not episode.done.wait(0.2):
                    progress.refresh(episode)
                progress.begin_finish(True, episode)
                result = episode.finish(True, extra={"camera_index_gaps": cameras.index_gaps if cameras else {}})
                finished.append(result)
                progress.complete(result)
                episode = None
                print("Saved test episode:", result, flush=True)
        else:
            from piper_teleop.piper_teleop_reviewed import KeyListener
            keys = KeyListener()
            keys.start()
            print("e=start | k=mark success | s=save | d=discard | r=re-anchor | g=gripper latch | q=quit", flush=True)
            print("Ctrl+C stops sending new targets; it is not a physical emergency stop.", flush=True)
            if not keys.enabled:
                raise CaptureFault("Interactive terminal required for teleop episode controls")
            while True:
                writer.check()
                if hub.error:
                    raise CaptureFault(hub.error)
                if episode and episode.error:
                    raise CaptureFault(episode.error)
                if finish_thread and not finish_thread.is_alive():
                    finish_thread = None
                    if finished and "error" in finished[-1]:
                        raise CaptureFault(finished[-1]["error"])
                    progress.complete(finished[-1])
                    print("Episode operation finished:", finished[-1], flush=True)
                progress.refresh(episode)
                key = keys.pop()
                if key in ("r", "g"):
                    teleop.commands.put(key)
                elif key == "q":
                    break
                elif key == "e" and episode is None and finish_thread is None:
                    episode = Episode(hub, config, writer, task)
                    progress.start()
                    print("Recording started", flush=True)
                elif key == "k" and episode:
                    episode.success = True
                    progress.mark_success(episode)
                    print("Marked successful", flush=True)
                elif key in ("s", "d") and episode:
                    if key == "s" and not episode.success:
                        print("Mark success with k before saving, or discard with d", flush=True)
                        continue
                    target, episode = episode, None
                    target.stop.set()
                    progress.begin_finish(key == "s", target)
                    def finish(target=target, save=key == "s"):
                        try:
                            finished.append(target.finish(save, extra={"camera_index_gaps": dict(cameras.index_gaps)}))
                        except Exception as exc:
                            finished.append({"error": str(exc)})
                    finish_thread = threading.Thread(target=finish, daemon=True)
                    finish_thread.start()
                time.sleep(0.01)
    except BaseException as exc:
        outcome["error"] = str(exc) or type(exc).__name__
        if hub.fault_details is not None:
            outcome["fault_details"] = hub.fault_details
        if progress is not None and not isinstance(exc, KeyboardInterrupt):
            progress.fail(outcome["error"])
        raise
    finally:
        # End control before waiting on disk or encoding.
        if teleop:
            teleop.close()
        stop_sources.set()
        if source_thread:
            source_thread.join(timeout=3)
        if cameras:
            cameras.close()
        if keys:
            keys.stop()
        if finish_thread:
            finish_thread.join(timeout=120)
            if not finish_thread.is_alive() and finished and progress:
                if "error" in finished[-1]:
                    progress.fail(finished[-1]["error"])
                else:
                    progress.complete(finished[-1])
        if episode and writer:
            try:
                if progress:
                    progress.begin_finish(False, episode)
                result = episode.finish(False, discard_reason=outcome.get("error") or "exit_unsaved_episode",
                                        extra={"fault_details": hub.fault_details})
                outcome.setdefault("discarded_episodes", []).append(result)
                if progress:
                    progress.complete(result)
            except Exception as exc:
                outcome["cleanup_error"] = str(exc)
                if progress:
                    progress.fail(str(exc))
        if writer:
            writer.close()
            if progress:
                progress.close(writer.num_episodes)
        outcome["source_events"] = hub.counts
        if cameras:
            outcome["camera_index_gaps"] = cameras.index_gaps
        outcome["wall_seconds"] = time.monotonic() - started_at
        outcome["cpu_seconds"] = sum(resource.getrusage(w).ru_utime + resource.getrusage(w).ru_stime
                                     for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
        outcome["parent_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        outcome["writer_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if (args.root / "capture").is_dir() and not args.preflight_only:
            from .writer import atomic_json
            atomic_json(args.root / "capture" / ("run_" + str(time.time_ns()) + ".json"), outcome)
        print("Capture result:", json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
