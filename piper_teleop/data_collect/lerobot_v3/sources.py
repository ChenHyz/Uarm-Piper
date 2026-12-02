"""Sources publish owned RGB buffers and actual SDK commands; no data writer here."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
import numpy as np

from .core import CAMERAS, CaptureFault, command_vector, vector


class GeminiCameras:
    def __init__(self, hub, config):
        self.hub, self.config = hub, config
        self.pipelines = []
        self.callbacks = []
        self.context = None
        self.metadata = {}
        self.counts = dict.fromkeys(CAMERAS, 0)
        self.last_index = {}
        self.index_gaps = dict.fromkeys(CAMERAS, 0)

    def start(self):
        from pyorbbecsdk import Context, Pipeline, Config, OBSensorType, OBFormat, OBFrameAggregateOutputMode
        self.context = Context()  # Must outlive pipelines and device handles.
        devices = self.context.query_devices()
        found = {devices.get_device_by_index(i).get_device_info().get_serial_number():
                 devices.get_device_by_index(i) for i in range(devices.get_count())}
        for key in CAMERAS:
            spec = self.config["cameras"][key]
            if spec["serial_number"] not in found:
                raise CaptureFault(f"Missing {key}, serial {spec['serial_number']}; found {list(found)}")
            pipe = Pipeline(found[spec["serial_number"]])
            profiles = pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            try:
                profile = profiles.get_video_stream_profile(self.config["width"], self.config["height"],
                                                            OBFormat.MJPG, self.config["fps"])
            except Exception as exc:
                supported = [str(profiles.get_stream_profile_by_index(i)) for i in range(profiles.get_count())]
                raise CaptureFault(f"No exact RGB MJPG profile for {key}: {supported}") from exc
            if profile is None:
                raise CaptureFault(f"Exact MJPG profile missing for {key}")
            cfg = Config()
            cfg.enable_stream(profile)  # The ONLY enabled stream is COLOR.
            cfg.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.ANY_SITUATION)
            callback = self._callback(key)
            self.callbacks.append(callback)
            pipe.start(cfg, callback)
            self.pipelines.append(pipe)
            self.metadata[key] = dict(spec, profile=str(profile), depth_enabled=False)
            try:
                param = pipe.get_camera_param()
                rgb = param.rgb_intrinsic
                intrinsic = {name: float(getattr(rgb, name)) for name in ("fx", "fy", "cx", "cy", "width", "height")}
                distortion = {name: float(getattr(param.rgb_distortion, name)) for name in ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2") if hasattr(param.rgb_distortion, name)}
                valid = (intrinsic["width"] == self.config["width"] and intrinsic["height"] == self.config["height"])
                self.metadata[key]["calibration"] = dict(rgb_intrinsic=intrinsic, distortion=distortion,
                                                          matches_stream_resolution=valid,
                                                          sdk_distortion_model=str(getattr(param.rgb_distortion, "model", "unknown")))
            except Exception as exc:
                self.metadata[key]["calibration"] = {"error": str(exc), "valid": False}
        # Measure a steady interval after both starts, excluding initialization.
        before = dict(self.counts)
        t0 = time.monotonic()
        time.sleep(self.config["warmup_s"])
        elapsed = time.monotonic() - t0
        rates = {key: (self.counts[key] - before[key]) / elapsed for key in CAMERAS}
        self.metadata["preflight_fps"] = rates
        if self.hub.error:
            raise CaptureFault(self.hub.error)
        if min(rates.values()) < self.config["min_camera_fps"]:
            raise CaptureFault(f"Camera preflight FPS too low: {rates}")
        return self.metadata

    def _callback(self, key):
        def receive(frames):
            host_ns = time.monotonic_ns()
            try:
                frame = frames.get_color_frame() if frames is not None else None
                if frame is None:
                    return
                index = int(frame.get_index())
                if key in self.last_index:
                    if index <= self.last_index[key]:
                        raise CaptureFault(f"{key}: nonincreasing device frame index")
                    self.index_gaps[key] += max(0, index - self.last_index[key] - 1)
                self.last_index[key] = index
                self.counts[key] += 1
                self.hub.publish(key, np.asanyarray(frame.get_data()).tobytes(), host_ns=host_ns,
                                 index=index, device_timestamp_us=int(frame.get_timestamp_us()),
                                 format=getattr(frame.get_format(), "name", str(frame.get_format())).split(".")[-1],
                                 width=frame.get_width(), height=frame.get_height())
            except Exception as exc:
                self.hub.fail(f"{key} callback: {exc}")
        return receive

    def close(self):
        errors = []
        for pipe in reversed(self.pipelines):
            try:
                pipe.stop()
            except Exception as exc:
                errors.append(str(exc))
        self.pipelines.clear()
        if errors:
            self.hub.fail(f"Camera shutdown: {errors}")


class CommandTap:
    """Transparent SDK proxy: publish only after both SDK send calls succeed."""
    def __init__(self, sdk, hub):
        self.sdk, self.hub = sdk, hub
        self.pending = None
        self.feedback_timestamps = {}

    def __getattr__(self, name):
        return getattr(self.sdk, name)

    def GetArmJointMsgs(self):
        packet = self.sdk.GetArmJointMsgs()
        self.feedback_timestamps["joint"] = packet.time_stamp
        return packet

    def GetArmGripperMsgs(self):
        packet = self.sdk.GetArmGripperMsgs()
        self.feedback_timestamps["gripper"] = packet.time_stamp
        return packet

    def JointCtrl(self, *joints):
        self.pending = None
        result = self.sdk.JointCtrl(*joints)
        self.pending = (list(joints), time.monotonic_ns())
        return result

    def GripperCtrl(self, opening, *args):
        result = self.sdk.GripperCtrl(opening, *args)
        sent_ns = time.monotonic_ns()
        if self.pending is not None:
            joints, joint_ns = self.pending
            self.pending = None
            self.hub.publish("action", command_vector(joints, opening), host_ns=sent_ns,
                             sdk_joint_int=joints, sdk_gripper_um=int(opening), joint_sent_ns=joint_ns,
                             gripper_sent_ns=sent_ns)
        return result


def make_teleop(hub):
    # Importing only here keeps synthetic/camera modes independent of CAN and serial.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from piper_teleop.piper_teleop_reviewed import PiperTeleop

    class RecordedPiper(PiperTeleop):
        def read_follower(self):
            q, grip = super().read_follower()  # Includes all existing feedback checks.
            # During the original ARM/seed constructor there is no recording tap.
            # Record timestamps of the exact packets read above, without querying
            # newer packets that could make older feedback appear fresh.
            if isinstance(self.piper, CommandTap):
                now_ns, wall = time.monotonic_ns(), time.time()
                stamps = [self.piper.feedback_timestamps[k] for k in ("joint", "gripper")]
                source_age = max(abs(wall - stamp) for stamp in stamps) * 1000
                hub.publish("state", vector([*q, grip]), host_ns=now_ns, source_age_ms=source_age,
                            device_wall_timestamps=stamps)
            return q, grip

    teleop = RecordedPiper(can_name="can0", dry_run=False)  # Original onsite ARM prompt is retained.
    teleop.piper = CommandTap(teleop.piper, hub)
    return teleop


class TeleopLoop:
    """Preserve the reviewed control/filter loop at its original 10 ms cadence."""
    def __init__(self, hub):
        self.hub, self.stop = hub, threading.Event()
        self.reader = self.teleop = self.thread = None
        self.commands = __import__("queue").SimpleQueue()

    def start(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from piper_teleop.piper_teleop_reviewed import ServoReader, SERVO_TIMEOUT_S
        self.reader = ServoReader(port="/dev/ttyUSB0", baudrate=115200)
        threading.Thread(target=self.reader.read_loop, kwargs={"hz": 100}, daemon=True).start()
        deadline = time.monotonic() + 4
        while True:
            _, age, error = self.reader.get_sample()
            if error:
                raise CaptureFault(error)
            if age <= SERVO_TIMEOUT_S:
                break
            if time.monotonic() > deadline:
                raise CaptureFault("No complete seven-channel U-Arm sample in 4 seconds")
            time.sleep(0.02)
        self.teleop = make_teleop(self.hub)
        self.thread = threading.Thread(target=self._run, daemon=True, name="OriginalPiperControl")
        self.thread.start()

    def _run(self):
        from piper_teleop.piper_teleop_reviewed import SERVO_TIMEOUT_S
        from arm_filters import EMAFilter, FilterChain, KalmanFilter
        chain = FilterChain([EMAFilter(dof=6, alpha=0.12), KalmanFilter(dof=6, Q=0.1, R=5.0)])
        grip = EMAFilter(dof=1, alpha=0.5)
        try:
            while not self.stop.is_set():
                master, age, error = self.reader.get_sample()
                if error or age > SERVO_TIMEOUT_S:
                    raise CaptureFault(f"U-Arm invalid/stale: {error}, {age:.3f}s")
                while not self.commands.empty():
                    key = self.commands.get_nowait()
                    if key == "r":
                        self.teleop.reanchor("manual r")
                    elif key == "g":
                        self.teleop.toggle_gripper_latch()
                self.teleop.send_cmd(list(chain.update(master[:6])) + [grip.update([master[6]])[0]])
                self.stop.wait(self.teleop.ctrl_dt)
        except Exception as exc:
            self.hub.fail(f"Teleop stopped: {exc}",
                          details=getattr(self.teleop, "last_tracking_fault", None))
            self.stop.set()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=3)
        if self.reader:
            self.reader.close()
        if self.teleop:
            self.teleop.close()


def synthetic_events(hub, config, index, *, host_ns=None, robot_only=False):
    now = time.monotonic_ns() if host_ns is None else host_ns
    if not robot_only:
        for k, name in enumerate(CAMERAS):
            rgb = np.zeros((config["height"], config["width"], 3), dtype=np.uint8)
            rgb[:, :config["width"] // 3, 0] = 220
            rgb[:, config["width"] // 3:2 * config["width"] // 3, 1] = 180
            rgb[:, 2 * config["width"] // 3:, 2] = 220
            rgb[0:20, :, :] = (index * 7 + k * 70) % 256
            hub.publish(name, rgb, host_ns=now, index=index, device_timestamp_us=index * 33333,
                        format="RGB", width=config["width"], height=config["height"])
    q = [0.05 * np.sin(index / 20 + i) for i in range(6)]
    state = vector([*q, 0.02 + 0.01 * np.sin(index / 10)])
    raw = [int(round(np.rad2deg(v + 0.005) * 1000)) for v in q]
    hub.publish("state", state, host_ns=now, source_age_ms=0)
    hub.publish("action", command_vector(raw, 35000), host_ns=now,
                sdk_joint_int=raw, sdk_gripper_um=35000, joint_sent_ns=now, gripper_sent_ns=now)
