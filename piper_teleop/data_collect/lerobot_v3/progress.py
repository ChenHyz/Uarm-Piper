"""Episode counts and low-rate terminal status; never called by robot control."""
from __future__ import annotations

import sys
import time


class CaptureProgress:
    """Use the official Writer's acknowledgements, not key presses, as commits."""
    def __init__(self, saved_episodes, root, fps, *, stream=None, interval_s=5.0):
        self.saved_episodes = int(saved_episodes)
        self.fps = fps
        self.stream = sys.stdout if stream is None else stream
        self.interval_s = interval_s
        self.phase = "idle"
        self.current_index = None
        self.frames = 0
        self.success = False
        self.error = None
        self._last_print = float("-inf")
        print(f"[数据集] {root}", file=self.stream, flush=True)
        self.refresh(force=True)

    def refresh(self, episode=None, *, force=False):
        if self.phase == "recording" and episode is not None:
            self.frames = episode.aligner.frames
            self.success = episode.success
        now = time.monotonic()
        if not force and now - self._last_print < self.interval_s:
            return
        labels = {"idle": "待录制", "recording": "正在录制", "saving": "正在保存",
                  "discarding": "正在舍弃", "error": "异常", "closed": "已结束"}
        parts = [f"[采集] 已保存 {self.saved_episodes} 个 episode", f"状态：{labels[self.phase]}"]
        if self.phase == "idle":
            parts.append(f"下一条：第 {self.saved_episodes + 1} 条（episode_index={self.saved_episodes}）")
        elif self.current_index is not None:
            parts.append(f"当前：第 {self.current_index + 1} 条（episode_index={self.current_index}）")
            parts.append(f"{self.frames} 帧 / {self.frames / self.fps:.1f} 秒")
        if self.phase == "recording":
            parts.append("已标记成功，仍在录制；按 s 保存" if self.success else "未标记成功")
        if self.phase == "error":
            parts.append(str(self.error))
        print(" | ".join(parts), file=self.stream, flush=True)
        self._last_print = now

    def start(self):
        self.phase = "recording"
        self.current_index = self.saved_episodes
        self.frames = 0
        self.success = False
        self.refresh(force=True)

    def mark_success(self, episode):
        self.refresh(episode, force=True)

    def begin_finish(self, save, episode):
        self.frames = episode.aligner.frames
        self.success = episode.success
        self.phase = "saving" if save else "discarding"
        self.refresh(force=True)

    def complete(self, result):
        if "episode" in result:
            index = int(result["episode"])
            self.saved_episodes = index + 1
            print(f"[保存完成] 第 {index + 1} 条（episode_index={index}），"
                  f"{result['frames']} 帧；累计 {self.saved_episodes} 个 episode",
                  file=self.stream, flush=True)
        else:
            print(f"[舍弃完成] 累计仍为 {self.saved_episodes} 个 episode",
                  file=self.stream, flush=True)
        self.phase = "idle"
        self.current_index = None
        self.frames = 0
        self.success = False
        self.refresh(force=True)

    def fail(self, message):
        self.error = str(message)
        self.phase = "error"
        self.refresh(force=True)

    def close(self, saved_episodes):
        self.saved_episodes = int(saved_episodes)
        self.current_index = None
        self.phase = "error" if self.error else "closed"
        self.refresh(force=True)
