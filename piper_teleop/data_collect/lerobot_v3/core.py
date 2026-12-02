"""Bounded event buffers and causal alignment on one host monotonic clock."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading
import time
import numpy as np
import cv2

CAMERAS = ("camera_0", "camera_1")
NAMES = ["q1", "q2", "q3", "q4", "q5", "q6", "gripper"]
TEST_MARKER = "SYNTHETIC_NOT_FOR_TRAINING"


def load_config(path):
    config = json.loads(Path(path).read_text())
    if set(config["cameras"]) != set(CAMERAS):
        raise ValueError("Exactly camera_0 and camera_1 are required")
    serials = [config["cameras"][k]["serial_number"] for k in CAMERAS]
    if len(set(serials)) != 2 or not all(serials):
        raise ValueError("Camera serial numbers must be nonempty and distinct")
    for key in ("fps", "width", "height", "writer_queue_size", "image_writer_threads"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["width"] % 2 or config["height"] % 2:
        raise ValueError("H.264 yuv420p needs even image dimensions")
    for key in ("warmup_s", "min_camera_fps", "max_camera_age_ms", "max_camera_skew_ms",
                "max_state_age_ms", "max_action_age_ms", "sample_delay_ms"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not 0 <= config["max_duplicate_fraction"] < 1:
        raise ValueError("Invalid max_duplicate_fraction")
    return config


class CaptureFault(RuntimeError):
    pass


class EventHub:
    """Publish copies without disk/network I/O; overflow of required history is fatal."""
    def __init__(self, capacity=256):
        self.lock = threading.Lock()
        self.events = {k: deque(maxlen=capacity) for k in (*CAMERAS, "state", "action")}
        self.error = None
        self.fault_details = None
        self.active_since = None
        self.counts = dict.fromkeys(self.events, 0)

    def fail(self, message, *, details=None):
        with self.lock:
            if self.error is None:
                self.error = str(message)
                self.fault_details = dict(details) if details is not None else None

    def publish(self, key, payload, *, host_ns=None, **metadata):
        event = dict(payload=payload, host_ns=time.monotonic_ns() if host_ns is None else int(host_ns),
                     **metadata)
        with self.lock:
            history = self.events[key]
            if history and event["host_ns"] < history[-1]["host_ns"]:
                self.error = f"{key}: non-monotonic event time"
                return
            # At least the newest previous sample must survive for causal selection.
            if len(history) == history.maxlen and self.active_since is not None:
                if history[1]["host_ns"] > self.active_since:
                    self.error = f"{key}: event history overrun"
                    return
            history.append(event)
            self.counts[key] += 1

    def snapshot(self, tick_ns):
        with self.lock:
            if self.error:
                raise CaptureFault(self.error)
            result = {}
            for key, history in self.events.items():
                result[key] = next((x for x in reversed(history) if x["host_ns"] <= tick_ns), None)
            self.active_since = tick_ns
            return result

    def idle(self):
        with self.lock:
            self.active_since = None


def vector(values):
    out = np.asarray(values, dtype=np.float32)
    if out.shape != (7,) or not np.isfinite(out).all():
        raise CaptureFault("Expected finite six joint radians plus gripper meters")
    return out.copy()


def command_vector(joints, gripper_um):
    if len(joints) != 6:
        raise CaptureFault("Expected six SDK joint commands")
    return vector([*np.deg2rad(np.asarray(joints, dtype=np.float64) / 1000), gripper_um / 1e6])


def decode_rgb(event, width, height):
    fmt = event.get("format", "RGB")
    if event.get("width", width) != width or event.get("height", height) != height:
        raise CaptureFault("Camera dimensions changed")
    if fmt == "MJPG":
        image = cv2.imdecode(np.frombuffer(event["payload"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise CaptureFault("Invalid MJPG frame")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif fmt == "RGB":
        image = np.asarray(event["payload"])
    else:
        raise CaptureFault(f"Unexpected color format {fmt}")
    if image.shape != (height, width, 3) or image.dtype != np.uint8:
        raise CaptureFault(f"Invalid RGB frame shape/dtype {image.shape}/{image.dtype}")
    return np.ascontiguousarray(image)


class Aligner:
    def __init__(self, hub, config, task):
        self.hub, self.config, self.task = hub, config, task
        self.previous = {}
        self.duplicates = dict.fromkeys(CAMERAS, 0)
        self.frames = 0

    def validate_episode(self):
        if self.frames < 2:
            raise CaptureFault("Cannot save fewer than two frames")
        if any(n / self.frames > self.config["max_duplicate_fraction"]
               for n in self.duplicates.values()):
            raise CaptureFault("Excessive duplicated camera frames at save")

    def frame(self, tick_ns):
        c = self.config
        events = self.hub.snapshot(tick_ns)
        ages = {}
        for key, event in events.items():
            if event is None:
                raise CaptureFault(f"{key}: no causal sample")
            ages[key] = (tick_ns - event["host_ns"]) / 1e6
            limit = c["max_camera_age_ms"] if key in CAMERAS else c[f"max_{key}_age_ms"]
            source_age = event.get("source_age_ms", 0)
            if not np.isfinite(source_age) or source_age < 0:
                raise CaptureFault(f"{key}: invalid source age")
            if ages[key] + source_age > limit:
                raise CaptureFault(f"{key}: stale sample ({ages[key] + source_age:.1f} ms > {limit})")
        skew = abs(events[CAMERAS[0]]["host_ns"] - events[CAMERAS[1]]["host_ns"]) / 1e6
        if skew > c["max_camera_skew_ms"]:
            raise CaptureFault(f"Camera host skew {skew:.1f} ms exceeds limit")
        frame = {"observation.state": vector(events["state"]["payload"]),
                 "action": vector(events["action"]["payload"]), "task": self.task}
        timing = {"tick_host_ns": tick_ns, "ages_ms": ages, "camera_skew_ms": skew,
                  "events": {}, "duplicate_camera_frames": {}}
        for key, event in events.items():
            timing["events"][key] = {k: v for k, v in event.items() if k not in ("payload",)}
        for key in CAMERAS:
            event = events[key]
            identity = (event["index"], event["host_ns"])
            repeated = self.previous.get(key) == identity
            self.duplicates[key] += int(repeated)
            self.previous[key] = identity
            timing["duplicate_camera_frames"][key] = repeated
            frame[f"observation.images.{key}"] = decode_rgb(event, c["width"], c["height"])
        self.frames += 1
        if self.frames >= c["fps"] * 2:
            if any(n / self.frames > c["max_duplicate_fraction"] for n in self.duplicates.values()):
                raise CaptureFault(f"Excessive duplicated camera frames: {self.duplicates}/{self.frames}")
        return frame, timing
