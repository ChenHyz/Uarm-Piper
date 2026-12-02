"""Hardware-free fault injection and official Writer/Reader integration."""
import json
from pathlib import Path
import queue
import sys
import tempfile
import unittest
import numpy as np

from .core import Aligner, CaptureFault, EventHub, load_config, command_vector
from .sources import CommandTap, synthetic_events
from .writer import WriterProcess

CONFIG = load_config(Path(__file__).with_name("config.json"))


class CoreTests(unittest.TestCase):
    def events(self):
        hub = EventHub()
        synthetic_events(hub, CONFIG, 1, host_ns=1_000_000_000)
        return hub

    def test_causal_no_future_and_no_stale(self):
        hub = self.events()
        align = Aligner(hub, CONFIG, "test")
        with self.assertRaisesRegex(CaptureFault, "no causal"):
            align.frame(999_999_999)
        frame, meta = align.frame(1_010_000_000)
        self.assertEqual(frame["observation.state"].shape, (7,))
        self.assertEqual(meta["ages_ms"]["camera_0"], 10)
        with self.assertRaisesRegex(CaptureFault, "stale"):
            align.frame(1_200_000_000)

    def test_skew_feedback_age_and_decode(self):
        hub = self.events()
        synthetic_events(hub, CONFIG, 2, host_ns=1_050_000_000, robot_only=True)
        hub.publish("camera_0", np.zeros((480,640,3),np.uint8), host_ns=1_050_000_000,
                    index=2, format="RGB")
        with self.assertRaisesRegex(CaptureFault, "skew"):
            Aligner(hub,CONFIG,"test").frame(1_050_000_000)
        hub = self.events()
        hub.publish("state", np.zeros(7), host_ns=1_001_000_000, source_age_ms=151)
        with self.assertRaisesRegex(CaptureFault, "stale"):
            Aligner(hub,CONFIG,"test").frame(1_001_000_000)

    def test_duplicates_are_marked(self):
        align = Aligner(self.events(),CONFIG,"test")
        align.frame(1_000_000_000)
        _, timing = align.frame(1_000_000_001)
        self.assertTrue(timing["duplicate_camera_frames"]["camera_0"])

    def test_overflow_and_clock_fault(self):
        hub = EventHub(capacity=2)
        hub.publish("state",np.zeros(7),host_ns=1)
        hub.publish("state",np.zeros(7),host_ns=2)
        hub.active_since=1
        hub.publish("state",np.zeros(7),host_ns=3)
        self.assertIn("overrun",hub.error)
        hub = self.events()
        hub.publish("state",np.zeros(7),host_ns=0)
        self.assertIn("non-monotonic",hub.error)

    def test_command_only_after_both_sdk_calls(self):
        class SDK:
            fail=False
            def JointCtrl(self,*args): return 42
            def GripperCtrl(self,*args):
                if self.fail: raise RuntimeError("send failed")
        hub=EventHub(); sdk=SDK(); tap=CommandTap(sdk,hub)
        self.assertEqual(tap.JointCtrl(1000,2000,3000,4000,5000,6000),42)
        self.assertEqual(hub.counts["action"],0)
        tap.GripperCtrl(12345,1000,1,0)
        event=hub.events["action"][-1]
        np.testing.assert_allclose(event["payload"],command_vector([1000,2000,3000,4000,5000,6000],12345))
        tap.JointCtrl(0,0,0,0,0,0); sdk.fail=True
        with self.assertRaisesRegex(RuntimeError,"send failed"): tap.GripperCtrl(0)
        self.assertEqual(hub.counts["action"],1)

    def test_short_episode_quality_gate(self):
        align = Aligner(self.events(), CONFIG, "test")
        align.frame(1_000_000_000)
        with self.assertRaisesRegex(CaptureFault, "fewer than two"):
            align.validate_episode()
        align.frame(1_000_000_001)
        with self.assertRaisesRegex(CaptureFault, "duplicated"):
            align.validate_episode()

    def test_short_faulted_episode_is_discarded_before_official_save(self):
        from .record import Episode
        from types import SimpleNamespace
        from unittest.mock import Mock
        import threading
        episode = Episode.__new__(Episode)
        episode.stop = threading.Event()
        episode.thread = SimpleNamespace(join=lambda **kwargs: None, is_alive=lambda: False)
        episode.aligner = Aligner(self.events(), CONFIG, "test")
        episode.aligner.frame(1_000_000_000)
        episode.aligner.frame(1_000_000_001)
        episode.error = None
        episode.success = True
        episode.writer = SimpleNamespace(queue_peak=0, call=Mock(return_value={}))
        with self.assertRaisesRegex(CaptureFault, "duplicated"):
            episode.finish(True)
        self.assertEqual(episode.writer.call.call_args.args, ("discard",))

    def test_noninteractive_motion_request_stops_before_hardware_import(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "never_created"
            result = subprocess.run(
                [sys.executable, "-m", "piper_teleop.data_collect.lerobot_v3.record",
                 "--mode", "teleop", "--enable-motion", "--root", str(target)],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Interactive onsite terminal required", result.stderr)
            self.assertFalse(target.exists())

    def test_invalid_feedback_age_is_rejected(self):
        for age in (float("nan"), float("inf"), -1):
            hub = self.events()
            hub.publish("state", np.zeros(7), host_ns=1_000_000_001, source_age_ms=age)
            with self.assertRaisesRegex(CaptureFault, "invalid source age"):
                Aligner(hub, CONFIG, "test").frame(1_000_000_001)

    def test_feedback_tap_keeps_exact_packet_timestamps(self):
        from types import SimpleNamespace
        class SDK:
            def GetArmJointMsgs(self): return SimpleNamespace(time_stamp=100.0)
            def GetArmGripperMsgs(self): return SimpleNamespace(time_stamp=101.0)
        tap = CommandTap(SDK(), EventHub())
        tap.GetArmJointMsgs()
        tap.GetArmGripperMsgs()
        self.assertEqual(tap.feedback_timestamps, {"joint": 100.0, "gripper": 101.0})

    def test_writer_queue_overflow(self):
        writer=WriterProcess.__new__(WriterProcess)
        writer.queue=queue.Queue(1); writer.queue.put({})
        writer.condition=__import__('threading').Condition(); writer.error=None
        writer.check=lambda:None
        with self.assertRaisesRegex(RuntimeError,"overflow"): writer.submit("frame")


class ProgressTests(unittest.TestCase):
    def progress(self, initial=6):
        from io import StringIO
        from .progress import CaptureProgress
        self.output = StringIO()
        return CaptureProgress(initial, "example_dataset", 30, stream=self.output)

    @staticmethod
    def episode(frames=90, success=False):
        from types import SimpleNamespace
        return SimpleNamespace(aligner=SimpleNamespace(frames=frames), success=success)

    def test_resume_count_changes_only_on_saved_ack(self):
        progress = self.progress()
        self.assertIn("已保存 6 个 episode", self.output.getvalue())
        self.assertIn("下一条：第 7 条（episode_index=6）", self.output.getvalue())
        progress.start()
        ep = self.episode(success=True)
        progress.mark_success(ep)
        self.assertEqual(progress.saved_episodes, 6)
        self.assertIn("已标记成功，仍在录制", self.output.getvalue())
        progress.begin_finish(True, ep)
        self.assertEqual(progress.saved_episodes, 6)
        self.assertEqual(progress.phase, "saving")
        progress.complete({"episode": 6, "frames": 90})
        self.assertEqual(progress.saved_episodes, 7)
        self.assertIn("下一条：第 8 条（episode_index=7）", self.output.getvalue())

    def test_discard_reuses_next_index(self):
        progress = self.progress()
        progress.start()
        progress.begin_finish(False, self.episode())
        self.assertEqual(progress.phase, "discarding")
        progress.complete({"id": "discard_ack"})
        self.assertEqual(progress.saved_episodes, 6)
        progress.start()
        self.assertEqual(progress.current_index, 6)

    def test_failure_does_not_increment_count(self):
        progress = self.progress()
        progress.start()
        progress.begin_finish(True, self.episode(success=True))
        progress.fail("writer failed")
        progress.close(6)
        self.assertEqual(progress.saved_episodes, 6)
        self.assertEqual(progress.phase, "error")
        self.assertIn("状态：异常", self.output.getvalue())

    def test_no_thirty_episode_limit_and_exit_uses_writer_total(self):
        progress = self.progress(initial=41)
        progress.start()
        self.assertEqual(progress.current_index, 41)
        self.assertIn("第 42 条", self.output.getvalue())
        progress.close(42)
        self.assertEqual(progress.saved_episodes, 42)
        self.assertIn("状态：已结束", self.output.getvalue())

    def test_heartbeat_is_throttled_and_reports_sampled_duration(self):
        from unittest.mock import patch
        progress = self.progress(initial=0)
        progress.start()
        with patch("piper_teleop.data_collect.lerobot_v3.progress.time.monotonic", return_value=100):
            progress.refresh(self.episode(), force=True)
            size = len(self.output.getvalue())
            progress.refresh(self.episode())
            self.assertEqual(len(self.output.getvalue()), size)
        self.assertIn("90 帧 / 3.0 秒", self.output.getvalue())


class OfficialRoundtrip(unittest.TestCase):
    def test_save_discard_resume_and_complete_readback(self):
        from .inspect import inspect
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"dataset"
            cfg=dict(CONFIG,width=64,height=48)
            def frames(writer,count,start=0):
                hub=EventHub(); align=Aligner(hub,cfg,"SYNTHETIC_NOT_FOR_TRAINING")
                for i in range(count):
                    timestamp=1_000_000_000+round((i+start)*1e9/30)
                    synthetic_events(hub,cfg,i,host_ns=timestamp)
                    frame,timing=align.frame(timestamp)
                    writer.submit("frame",frame=frame,timing=timing)
            writer=WriterProcess(sys.executable,root,"local/test", "synthetic",cfg)
            try:
                self.assertEqual(writer.num_episodes, 0)
                frames(writer,5); writer.call("discard")
                self.assertEqual(writer.num_episodes, 0)
                frames(writer,8); writer.call("save",success=False)
                self.assertEqual(writer.num_episodes, 1)
                frames(writer,7); writer.call("save",success=False)
                self.assertEqual(writer.num_episodes, 2)
            finally: writer.close()
            report=inspect(root,all_frames=True)
            self.assertEqual(report["total_frames"],15)
            writer=WriterProcess(sys.executable,root,"local/test","synthetic",cfg,resume=True)
            try:
                self.assertEqual(writer.num_episodes, 2)
                frames(writer,6); writer.call("save",success=False)
                self.assertEqual(writer.num_episodes, 3)
            finally: writer.close()
            report=inspect(root,all_frames=True)
            self.assertEqual(report["total_frames"],21)
            self.assertEqual(len(report["episodes"]),3)
            self.assertFalse(report["trainable"])
            with self.assertRaisesRegex(ValueError, "must not be used for training"):
                inspect(root, require_trainable=True)
            self.assertFalse((root / "capture/quality.json").exists())

    def test_unclean_writer_exit_blocks_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"incomplete"
            writer=WriterProcess(sys.executable,root,"local/incomplete","synthetic",CONFIG)
            writer.process.terminate()
            writer.process.wait(timeout=10)
            writer.close()
            manifest=json.loads((root/"capture/session.json").read_text())
            self.assertFalse(manifest["finalized"])
            with self.assertRaisesRegex(RuntimeError,"Unclean session"):
                WriterProcess(sys.executable,root,"local/incomplete","synthetic",CONFIG,resume=True)


class RecoveryTests(unittest.TestCase):
    def make_source(self, base):
        from .writer import atomic_json
        root = Path(base) / "source"
        cfg = dict(CONFIG, width=64, height=48)
        writer = WriterProcess(sys.executable, root, "local/recovery", "synthetic", cfg)
        try:
            hub = EventHub()
            align = Aligner(hub, cfg, "SYNTHETIC_NOT_FOR_TRAINING")
            for i in range(8):
                tick = 1_000_000_000 + round(i * 1e9 / 30)
                synthetic_events(hub, cfg, i, host_ns=tick)
                frame, timing = align.frame(tick)
                writer.submit("frame", frame=frame, timing=timing)
            writer.call("save", success=False)
        finally:
            writer.close()
        path = root / "capture/session.json"
        manifest = json.loads(path.read_text())
        manifest["finalized"] = False
        atomic_json(path, manifest)
        return root, cfg

    def test_verified_copy_preserves_original_and_can_resume(self):
        from .recover import recover, snapshot
        from .inspect import inspect
        with tempfile.TemporaryDirectory() as tmp:
            source, cfg = self.make_source(tmp)
            before = snapshot(source)
            output = Path(tmp) / "recovered"
            report = recover(source, output)
            self.assertEqual(snapshot(source), before)
            self.assertFalse(json.loads((source / "capture/session.json").read_text())["finalized"])
            self.assertTrue(json.loads((output / "capture/session.json").read_text())["finalized"])
            self.assertEqual(report["verified_frames"], 8)
            self.assertTrue(report["core_files_unchanged"])
            writer = WriterProcess(sys.executable, output, "local/recovery", "synthetic", cfg, resume=True)
            try:
                self.assertEqual(writer.num_episodes, 1)
            finally:
                writer.close()
            checked = inspect(output, all_frames=True)
            self.assertEqual(checked["total_frames"], 8)
            self.assertTrue(checked["session_finalized"])

    def test_inconsistent_frames_never_receive_clean_marker(self):
        from .recover import recover
        with tempfile.TemporaryDirectory() as tmp:
            source, _ = self.make_source(tmp)
            timing = source / "capture/episode_000000.jsonl"
            timing.write_text("\n".join(timing.read_text().splitlines()[:-1]) + "\n")
            output = Path(tmp) / "rejected"
            with self.assertRaises(AssertionError):
                recover(source, output)
            self.assertFalse(json.loads((output / "capture/session.json").read_text())["finalized"])
            self.assertFalse((output / "capture/recovery.json").exists())
            self.assertFalse(json.loads((source / "capture/session.json").read_text())["finalized"])

    def test_active_writer_lock_blocks_recovery(self):
        import fcntl
        from .recover import recover
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            with (Path(tmp) / "source.capture.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "still in use"):
                    recover(source, Path(tmp) / "recovered")
            self.assertFalse((Path(tmp) / "recovered").exists())


class RecorderInterruptTests(unittest.TestCase):
    def test_terminal_sigint_preserves_saved_episode_and_finalizes(self):
        import os
        import signal
        import subprocess
        import threading
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "SYNTHETIC_NOT_FOR_TRAINING_sigint"
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps(dict(CONFIG, width=64, height=48)))
            command = [sys.executable, "record_lerobot.py", "--mode", "synthetic",
                       "--config", str(cfg), "--root", str(root), "--seconds", "1", "--episodes", "20"]
            proc = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[3],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, start_new_session=True)
            events = queue.Queue()
            lines = []
            def read():
                for line in proc.stdout:
                    lines.append(line)
                    events.put(line)
            thread = threading.Thread(target=read, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 40
                while True:
                    remaining = deadline - time.monotonic()
                    self.assertGreater(remaining, 0, "No saved episode before interrupt: " + "".join(lines[-20:]))
                    line = events.get(timeout=max(0.1, remaining))
                    if line.startswith("[保存完成]"):
                        break
                # Match Ctrl+C delivered to the whole foreground recorder group.
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=30)
                thread.join(timeout=3)
                manifest = json.loads((root / "capture/session.json").read_text())
                self.assertTrue(manifest["finalized"], "".join(lines[-30:]))
                info = json.loads((root / "meta/info.json").read_text())
                self.assertGreaterEqual(info["total_episodes"], 1)
                from .inspect import inspect
                checked = inspect(root, all_frames=True)
                self.assertEqual(checked["total_frames"], info["total_frames"])
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)
                thread.join(timeout=3)
                proc.stdout.close()


class CacheAndRunTests(unittest.TestCase):
    @staticmethod
    def frames(writer, cfg, count):
        hub = EventHub()
        align = Aligner(hub, cfg, "SYNTHETIC_NOT_FOR_TRAINING")
        for i in range(count):
            tick = 1_000_000_000 + round(i * 1e9 / cfg["fps"])
            synthetic_events(hub, cfg, i, host_ns=tick)
            frame, timing = align.frame(tick)
            writer.submit("frame", frame=frame, timing=timing)

    def test_long_discard_then_short_save_has_no_old_video_frames(self):
        from .inspect import inspect
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = dict(CONFIG, width=64, height=48)
            writer = WriterProcess(sys.executable, root, "local/cache", "synthetic", cfg)
            try:
                self.frames(writer, cfg, 16)
                result = writer.call("discard", reason="test_long_discard")
                self.assertEqual(writer.num_episodes, 0)
                self.assertFalse(list((root / "images").rglob("*.png")))
                rejected = root / result["quarantine"]
                info = json.loads((rejected / "rejection.json").read_text())
                self.assertEqual(info["state"], "quarantined")
                self.assertEqual(sum(info["camera_png_counts"].values()), 32)
                self.frames(writer, cfg, 3)
                writer.call("save", success=False)
            finally:
                writer.close()
            report = inspect(root, all_frames=True)
            self.assertEqual(report["total_frames"], 3)
            self.assertEqual(len(report["episodes"]), 1)

    def test_resume_quarantines_orphans_and_retains_run_metadata(self):
        from PIL import Image
        from .inspect import inspect
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = dict(CONFIG, width=64, height=48)
            writer = WriterProcess(sys.executable, root, "local/cache", "synthetic", cfg)
            first_run = writer.run_id
            try:
                writer.call("metadata", metadata={"control_parameters": {"profile": "first"}})
                self.frames(writer, cfg, 8)
                writer.call("save", success=False)
            finally:
                writer.close()
            ds = LeRobotDataset("local/cache", root=root, video_backend="pyav")
            for key in ds.meta.video_keys:
                directory = ds._get_image_file_dir(1, key)
                directory.mkdir(parents=True)
                for i in range(10):
                    Image.new("RGB", (64, 48), "blue").save(directory / f"orphan_{i:06d}.png")
            (root / "capture/pending.jsonl").write_text("{}\n")
            writer = WriterProcess(sys.executable, root, "local/cache", "synthetic", cfg, resume=True)
            second_run = writer.run_id
            try:
                self.assertEqual(writer.num_episodes, 1)
                self.assertFalse(list((root / "images").rglob("*.png")))
                self.assertFalse((root / "capture/pending.jsonl").exists())
                writer.call("metadata", metadata={"control_parameters": {"profile": "second"}})
                self.frames(writer, cfg, 4)
                writer.call("save", success=False)
            finally:
                writer.close()
            self.assertNotEqual(first_run, second_run)
            for ident, label in ((first_run, "first"), (second_run, "second")):
                m = json.loads((root / "capture/runs" / ident / "hardware.json").read_text())
                self.assertEqual(m["control_parameters"]["profile"], label)
            self.assertEqual(json.loads((root / "capture/episode_000001.json").read_text())["capture_run_id"], second_run)
            report = inspect(root, all_frames=True)
            self.assertEqual(report["total_frames"], 12)
            self.assertEqual(len(report["episodes"]), 2)

    def test_faulted_episode_discard_is_success_not_cleanup_failure(self):
        from types import SimpleNamespace
        from .record import Episode
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = dict(CONFIG, width=64, height=48)
            writer = WriterProcess(sys.executable, root, "local/cache", "synthetic", cfg)
            try:
                self.frames(writer, cfg, 6)
                ep = Episode.__new__(Episode)
                ep.stop = threading.Event()
                ep.thread = SimpleNamespace(join=lambda **kwargs: None, is_alive=lambda: False)
                ep.aligner = SimpleNamespace(frames=6, duplicates={"camera_0": 0, "camera_1": 0})
                ep.error = "tracking fault"
                ep.success = False
                ep.writer = writer
                result = ep.finish(False)
                self.assertEqual(result["discarded_frames"], 6)
                self.assertEqual(writer.num_episodes, 0)
                rejected = root / result["quarantine"]
                self.assertEqual(json.loads((rejected / "rejection.json").read_text())["reason"], "tracking fault")
                self.assertFalse(list((root / "images").rglob("*.png")))
            finally:
                writer.close()
            self.assertTrue(json.loads((root / "capture/session.json").read_text())["finalized"])

    def test_real_writer_cleanup_error_is_not_suppressed(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .record import Episode
        import threading
        ep = Episode.__new__(Episode)
        ep.stop = threading.Event()
        ep.thread = SimpleNamespace(join=lambda **kwargs: None, is_alive=lambda: False)
        ep.aligner = SimpleNamespace(frames=6, duplicates={"camera_0": 0, "camera_1": 0})
        ep.error = "tracking fault"
        ep.success = False
        ep.writer = SimpleNamespace(queue_peak=0, call=Mock(side_effect=RuntimeError("disk failed")))
        with self.assertRaisesRegex(RuntimeError, "disk failed"):
            ep.finish(False)


class EmptyResumeTests(unittest.TestCase):
    def test_empty_session_can_resume_repeatedly_then_save(self):
        from .inspect import inspect
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = dict(CONFIG, width=64, height=48)
            for resume in (False, True, True):
                writer = WriterProcess(sys.executable, root, "local/empty", "synthetic", cfg, resume=resume)
                self.assertEqual(writer.num_episodes, 0)
                writer.close()
                self.assertTrue(json.loads((root / "capture/session.json").read_text())["finalized"])
            writer = WriterProcess(sys.executable, root, "local/empty", "synthetic", cfg, resume=True)
            try:
                CacheAndRunTests.frames(writer, cfg, 8)
                result = writer.call("save", success=False)
                self.assertEqual(result["episode"], 0)
            finally:
                writer.close()
            report = inspect(root, all_frames=True)
            self.assertEqual(report["total_frames"], 8)
            self.assertEqual(len(report["episodes"]), 1)

    def test_discarded_first_episode_resume_preserves_archive_and_then_appends(self):
        from .inspect import inspect
        from .recover import snapshot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = dict(CONFIG, width=64, height=48)
            writer = WriterProcess(sys.executable, root, "local/empty", "synthetic", cfg)
            CacheAndRunTests.frames(writer, cfg, 13)
            result = writer.call("discard", reason="simulated CAN feedback fault")
            writer.close()
            archive = root / result["quarantine"]
            before = snapshot(archive)
            runs_before = snapshot(root / "capture/runs")
            for count in (8, 3):
                writer = WriterProcess(sys.executable, root, "local/empty", "synthetic", cfg, resume=True)
                try:
                    CacheAndRunTests.frames(writer, cfg, count)
                    writer.call("save", success=False)
                finally:
                    writer.close()
            self.assertEqual(snapshot(archive), before)
            after_runs = snapshot(root / "capture/runs")
            self.assertTrue(all(after_runs.get(k) == v for k, v in runs_before.items()))
            self.assertFalse(list((root / "images").rglob("*.png")))
            report = inspect(root, all_frames=True)
            self.assertEqual(report["total_frames"], 11)
            self.assertEqual(len(report["episodes"]), 2)

    def test_empty_counts_with_data_files_are_refused_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = dict(CONFIG, width=64, height=48)
            writer = WriterProcess(sys.executable, root, "local/empty", "synthetic", cfg)
            writer.close()
            path = root / "data/chunk-000/file-000.parquet"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"do not overwrite contradictory data")
            manifest = (root / "capture/session.json").read_bytes()
            with self.assertRaisesRegex(RuntimeError, "Empty resume refused.*unexpected committed files"):
                WriterProcess(sys.executable, root, "local/empty", "synthetic", cfg, resume=True)
            self.assertEqual(path.read_bytes(), b"do not overwrite contradictory data")
            self.assertEqual((root / "capture/session.json").read_bytes(), manifest)
