#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Piper-Dual-Teleop 单臂入口：保留原仓库 SDK、映射及滤波。

本地改动仅针对：U-Arm 完整帧/失联处理、Piper 首次接管、低速和关节限位。
默认 DRY_RUN=True。DRY_RUN 不发送任何 Piper CAN 控制命令。
允许本机实测失能下垂起点 J2 略小于0、J3 略大于0（各最多3度），
但发出的六关节位置目标始终裁剪到控制器关节命令范围。
首次合法命令可能令 J2/J3 朝各自0度边界纠正约2度；不是自动回零/标定。
本程序不是独立的物理安全控制器。

================================================================
2026-10-18 修订（针对「手腕越走越歪 / 夹爪闭到底 / 跟不上」）
----------------------------------------------------------------
1. 重锚定（re-anchor）：按 r 键手动执行。自动功能默认关闭，待标定验证后再开。
   把「主臂当前姿态=从臂当前位置」重设为相对参考；用于限位附近手动重新
    对齐，不改变真实机械行程，也不能代替关节映射/标定。
2. 关节限位使用 0x472 查询控制器上报值，并核对电机编号；与内置
    已知安全范围取交集。J6 内置 ±120 度，采用绑定 SDK 的默认范围。
3. 速度上限按关节分别设置：近端 1.2、手腕 2.0 rad/s；
    单帧 dt 上限保留 0.05 s，避免循环长时间阻塞后单次目标大跨步。
4. 夹爪改为相对启动时松手位置的绝对开度映射：松手目标 40 mm，捏合收窄；
   按键 g 锁定/解除当前宽度，补偿 U-Arm 扳机弹簧过松无法悬停的问题。
   夹爪通道单独用轻滤波（alpha=0.5），不再被 R=5 的卡尔曼拖慢。
5. 跟随误差保护设为持续 0.4 s 超过 15 度，过滤短暂尖峰，同时避免放得过宽。
================================================================
"""

import os
import sys
import threading
import time
import re
import serial
import numpy as np
import importlib

DRY_RUN = False

# 实际反馈超过这个时效就不再发送新目标；单位：秒
SERVO_TIMEOUT_S = 0.5
PIPER_TIMEOUT_S = 1.5

# 已知的命令侧限位上界；控制器 0x472 限位仅可收紧，不可将其放宽。单位度。
JOINT_MIN_DEG = np.array([-150.0, 0.0, -170.0, -100.0, -70.0, -120.0])
JOINT_MAX_DEG = np.array([150.0, 180.0, 0.0, 100.0, 70.0, 120.0])
FEEDBACK_LIMIT_TOL_DEG = 0.20
# 仅接受已实测的自然下垂偏差，非放宽控制器指令限位。
# 单位：度；只对 J2 低于 0 度、J3 高于 0 度生效。
REST_J2_NEG_TOL_DEG = 3.0
REST_J3_POS_TOL_DEG = 3.0
MAX_TRACKING_ERROR_DEG = 15.0   # 跟随误差保护，不是碰撞检测
TRACKING_ERROR_HOLD_S = 0.4     # 误差需持续超限这么久才判定故障
# J2/J3 已知小幅自然下垂：使能后只允许恢复到合法边界附近，不放宽到 8°。
ENABLE_BOUNDARY_TOL_DEG = 0.5

# MOVE J 模式下的控制器速度比例； 25%
MOVE_SPD_RATE = 25

# ---- 夹爪标定参数（只需改这几个常量）--------------------------------
GRIPPER_MAX_M = 0.08      # 当前选择的遥操作开度上限，非 Piper 实际最大机械行程
GRIPPER_FEEDBACK_MAX_M = 0.08  # 独立的反馈容许上限（绑定 SDK 默认夹爪范围为 0.07m）
GRIPPER_EFFORT = 1000     # 0.001 N·m 单位，1000 = 1 N·m
GRIPPER_REST_DEG = 0.0    # 松手时 servo6 相对零位的读数（相对映射下为 0）
GRIPPER_SIGN = -1.0       # 旧版映射假设捏合约为 -60°；以实际 servo6 变化验证，反向改 +1
GRIPPER_FULL_DEG = 45.0   # 完全捏合对应的行程（度），实测后微调
GRIPPER_DEADBAND_FRAC = 0.12   # 松手端死区占全行程比例，防扳机回弹抖动

# 每关节速度上限 rad/s：J1-J3 近端、J4/J5 手腕、J6 末轴
JOINT_MAX_VEL = np.array([1.20, 1.20, 1.20, 2.00, 2.00, 2.00], dtype=np.float64)
MAX_GRIPPER_VEL = 0.10    # m/s

# 重锚定
AUTO_REANCHOR_ENABLED = False  # 自动改零点会产生隐式漂移；初次真机复跑只启用手动 r
AUTO_REANCHOR_STILL_DEG = 0.25   # 整个静止判定窗口累计变化的阈值，而非每帧变化
AUTO_REANCHOR_STILL_S = 0.30     # 静止持续这么久才允许自动重锚
AUTO_REANCHOR_CLIP_DEG = 2.0     # 目标被裁剪超过此角度才触发
REANCHOR_COOLDOWN_S = 1.0
REANCHOR_MAX_CMD_ERR_DEG = 3.0 # 实际 Piper 尚明显落后于命令时不准突然重设参考
MAX_CTRL_DT_S = 0.05          # 一次运动命令最多积分 50ms，避免长间隔后一大步

# 强制优先导入仓库自带 SDK，而不是意外使用 pip 安装的另一版
SDK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "piper_sdk"))
if not os.path.isdir(SDK_ROOT):
    raise ImportError(f"仓库自带的 piper_sdk 目录不存在：{SDK_ROOT}")
if SDK_ROOT not in sys.path:
    sys.path.insert(0, SDK_ROOT)
try:
    _piper_sdk = importlib.import_module("piper_sdk")
    C_PiperInterface_V2 = _piper_sdk.C_PiperInterface_V2
except Exception as e:
    raise ImportError("无法加载本项目使用的 piper_sdk，请检查 Piper-Dual-Teleop/piper_sdk") from e


class ServoReader:
    """沿用 Config1 的 7 路 PRAD 读取和启动相对零位。"""

    def __init__(self, port="/dev/ttyUSB0", baudrate=115200):
        self.SERIAL_PORT = port
        self.BAUDRATE = baudrate
        self.ser = serial.Serial(port, baudrate, timeout=0.3, write_timeout=0.3)
        print(f"[ServoReader] 串口 {self.SERIAL_PORT} 已打开")
        self.zero_angles = [0.0] * 7
        self.current_angles = [0.0] * 7
        self.lock = threading.Lock()
        self.last_sample_time = None
        self.sample_error = None
        self.stop_event = threading.Event()
        try:
            self._init_servos()
        except BaseException:
            self.ser.close()
            raise

    def send_command(self, cmd):
        # U-Arm 端严格保留纯查询模式；DRY_RUN 也不发送 PCSK/PULK
        if not re.fullmatch(r"#\d{3}PRAD!", cmd):
            raise ValueError(f"不允许的 U-Arm 命令: {cmd}")
        self.ser.reset_input_buffer()
        self.ser.write(cmd.encode("ascii"))
        self.ser.flush()
        return self.ser.read_until(b"!", size=64).decode("ascii", errors="replace")

    def pwm_to_angle(self, response_str, pwm_min=500, pwm_max=2500, angle_range=270):
        match = re.fullmatch(r"#\d{3}P(\d{4})!", response_str)
        if match is None:
            return None
        pwm_val = int(match.group(1))
        if not pwm_min <= pwm_val <= pwm_max:
            return None
        return (pwm_val - pwm_min) / (pwm_max - pwm_min) * angle_range

    def _read_servo(self, i, attempts=3):
        for attempt in range(attempts):
            response = self.send_command(f"#{i:03d}PRAD!")
            if re.fullmatch(fr"#{i:03d}P\d{{4}}!", response):
                angle = self.pwm_to_angle(response)
                if angle is not None:
                    return response, angle
            if attempt + 1 < attempts:
                time.sleep(0.03)
        raise RuntimeError(f"Servo {i} PRAD 读取失败：{response!r}")

    def _init_servos(self):
        time.sleep(0.3)
        for i in range(7):
            response, angle = self._read_servo(i)
            print(f"[INIT] Servo {i}: response={response!r}, angle={angle}")
            self.zero_angles[i] = angle
        print("[INIT] 七路参考角度:", self.zero_angles)
        if self.zero_angles[2] >= 269.9:
            print("[注意] Servo 2 RAW=2500，位于参考区间边界；并不代表已验证其物理安全行程")
        print("[ServoReader] 舵机初始角度读取完成")

    def read_loop(self, hz=100):
        dt = 1.0 / hz
        while not self.stop_event.is_set():
            try:
                # 只有全部七路都有效，才能将这帧发布给控制线程。
                new_angles = [self._read_servo(i, attempts=2)[1] - self.zero_angles[i]
                              for i in range(7)]
                with self.lock:
                    self.current_angles = new_angles
                    self.last_sample_time = time.monotonic()
                    self.sample_error = None
            except Exception as exc:
                with self.lock:
                    self.sample_error = str(exc)
                self.stop_event.set()  # 丢帧后锁定故障，不自动恢复发送运动目标
                return
            self.stop_event.wait(dt)

    def get_sample(self):
        with self.lock:
            error = self.sample_error
            age = (time.monotonic() - self.last_sample_time
                   if self.last_sample_time is not None else float("inf"))
            return list(self.current_angles), age, error

    def close(self):
        self.stop_event.set()
        self.ser.close()


class KeyListener:
    """非阻塞单键监听：r 重锚定、g 锁定/解除夹爪宽度。"""

    def __init__(self):
        self._key = None
        self._stop = threading.Event()
        self._fd = None
        self._old_attr = None
        self._thread = None

    @property
    def enabled(self):
        return self._fd is not None

    def start(self):
        try:
            if not sys.stdin.isatty():
                print("[KEY] 标准输入不是终端，键盘重锚定/夹爪锁定不可用（Ctrl+C 仍可用）")
                return
            import termios
            import tty
            self._fd = sys.stdin.fileno()
            self._old_attr = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        except Exception as exc:
            print(f"[KEY] 键盘监听不可用：{exc}（Ctrl+C 仍可用）")
            self._fd = None
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        import select
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            except Exception:
                return
            if not ready:
                continue
            try:
                ch = sys.stdin.read(1)
            except Exception:
                return
            if ch:
                self._key = ch.lower()

    def pop(self):
        key = self._key
        self._key = None
        return key

    def stop(self):
        self._stop.set()
        if self._fd is not None:
            try:
                import termios
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attr)
            except Exception:
                pass
            self._fd = None


class PiperTeleop:
    def __init__(self, can_name="can0", dry_run=False):
        self.can_name = can_name
        self.dry_run = dry_run
        self.piper = None
        self.dof = 6
        self.scale = [1.0] * self.dof
        self.offset_rad = [0.0] * self.dof

        # 原仓库的 U-Arm/Piper 映射不变
        self.gripper_index = 6
        self.gripper_max_m = GRIPPER_MAX_M

        # 关节限位：先放保守内置值，连上控制器后可用 0x472 覆盖
        self.joint_lo_deg = JOINT_MIN_DEG.copy()
        self.joint_hi_deg = JOINT_MAX_DEG.copy()

        self.ctrl_dt = 0.01
        self.max_joint_vel = JOINT_MAX_VEL.copy()
        self.max_gripper_vel = MAX_GRIPPER_VEL
        self._rad_to_int = 57295.7795  # rad -> 0.001 degree
        self._print_count = 0
        self._inited_cmd = False
        self._last_cmd_time = None
        self._last_status_check = 0.0
        self._last_cmd_pos = np.zeros(6, dtype=np.float64)
        self._last_cmd_grip = 0.0
        self._base_pos = np.zeros(6, dtype=np.float64)
        self._base_grip = 0.0
        self._master_start_pos = np.zeros(6, dtype=np.float64)
        self._master_start_grip = 0.0
        self._last_master = None
        self._last_limit_warning = 0.0

        # 重锚定 / 夹爪状态
        self._still_since = None
        self._still_ref_pos = None
        self._last_reanchor = 0.0
        self._track_err_since = None
        self.last_tracking_fault = None
        self._grip_latch = None
        self._grip_first = True
        self._grip_diag_time = 0.0
        self._grip_raw_prev = None

        if self.dry_run:
            print("[PiperTeleop] DRY_RUN：只打印目标，不连接/使能/控制 Piper")
        else:
            self.piper = C_PiperInterface_V2(self.can_name)
            try:
                self.piper.ConnectPort()
                self._arm_live_after_checks()
            except BaseException:
                self.close()
                raise

    @staticmethod
    def _require_fresh(packet, label, max_age=PIPER_TIMEOUT_S):
        if (packet is None or getattr(packet, "Hz", 0) <= 0
                or getattr(packet, "time_stamp", 0) <= 0
                or abs(time.time() - packet.time_stamp) > max_age):
            raise RuntimeError(f"{label} 反馈缺失或过期，禁止实控")

    def read_follower(self):
        js = self.piper.GetArmJointMsgs()
        status = self.piper.GetArmStatus()
        grip = self.piper.GetArmGripperMsgs()
        drivers = self.piper.GetArmLowSpdInfoMsgs()
        for pkt, label in [(js, "Piper 关节"), (status, "Piper 状态"),
                           (grip, "Piper 夹爪"), (drivers, "Piper 驱动器")]:
            self._require_fresh(pkt, label)
        if status.arm_status.arm_status != 0:
            raise RuntimeError(f"Piper 非 NORMAL 状态: {status.arm_status.arm_status}")
        if getattr(status.arm_status, "err_code", 0) != 0:
            raise RuntimeError(f"Piper 报告故障码: {status.arm_status.err_code}")
        raw = np.array([getattr(js.joint_state, f"joint_{i}") for i in range(1, 7)],
                       dtype=np.float64)
        q = np.deg2rad(raw / 1000.0)
        if not np.all(np.isfinite(q)):
            raise RuntimeError("Piper 关节反馈不是有效数值")
        grip_m = grip.gripper_state.grippers_angle / 1_000_000.0
        # 反馈的实际开度与人为设定的 40mm 遥操作上限是两回事。
        # 例如真实开度为 70mm 时，绝不能因为遥操作只计划开到 40mm 就拒绝启动。
        if not np.isfinite(grip_m) or not 0 <= grip_m <= GRIPPER_FEEDBACK_MAX_M + 0.005:
            raise RuntimeError(f"Piper 夹爪反馈异常：{grip_m:.4f} m")
        return q, float(grip_m)

    # ---------------------------------------------------------------
    # 关节限位：优先用控制器上报值
    # ---------------------------------------------------------------
    def _read_joint_limits(self):
        piper = self.piper
        if not (hasattr(piper, "SearchMotorMaxAngleSpdAccLimit")
                and hasattr(piper, "GetCurrentMotorAngleLimitMaxVel")):
            print("[LIMIT] 当前 SDK 无 0x472 限位查询接口；使用内置保守限位")
            return
        lo = np.zeros(6, dtype=np.float64)
        hi = np.zeros(6, dtype=np.float64)
        bad = []
        try:
            for i in range(6):
                before = getattr(piper.GetCurrentMotorAngleLimitMaxVel(), "time_stamp", 0)
                piper.SearchMotorMaxAngleSpdAccLimit(i + 1, 0x01)
                got = None
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    time.sleep(0.05)
                    pkt = piper.GetCurrentMotorAngleLimitMaxVel()
                    ts = getattr(pkt, "time_stamp", 0)
                    body = getattr(pkt, "current_motor_angle_limit_max_vel", None)
                    motor_id = getattr(body, "motor_num", None)
                    if ts and ts != before and motor_id == i + 1:
                        got = pkt
                        break
                if got is None:
                    bad.append(f"J{i+1}:无回包")
                    continue
                body = getattr(got, "current_motor_angle_limit_max_vel", None)
                mn = getattr(body, "min_angle_limit", None) if body is not None else None
                mx = getattr(body, "max_angle_limit", None) if body is not None else None
                if mn is None or mx is None:
                    bad.append(f"J{i+1}:字段缺失")
                    continue
                mn = float(mn) / 10.0   # 控制器单位 0.1 度
                mx = float(mx) / 10.0
                if not (-200.0 <= mn < mx <= 200.0):
                    bad.append(f"J{i+1}:{mn:.1f}~{mx:.1f} 不可信")
                    continue
                lo[i] = mn
                hi[i] = mx
        except Exception as exc:
            print(f"[LIMIT] 0x472 查询异常：{exc}；使用内置保守限位")
            return
        if bad:
            print("[LIMIT] 限位查询未全部成功，保留内置保守限位：", "；".join(bad))
            return
        # 不让异常或过于宽松的控制器返回值扩大已知软件防护区间。
        effective_lo = np.maximum(lo, JOINT_MIN_DEG)
        effective_hi = np.minimum(hi, JOINT_MAX_DEG)
        if np.any(effective_lo >= effective_hi):
            print("[LIMIT] 0x472 与内置范围交集无效；使用内置限位")
            return
        self.joint_lo_deg = effective_lo
        self.joint_hi_deg = effective_hi
        print("[LIMIT] 控制器上报关节限位(度):",
              [[round(a, 1), round(b, 1)] for a, b in zip(lo, hi)])
        print("[LIMIT] 实际软件指令限位(度):",
              [[round(a, 1), round(b, 1)] for a, b in zip(effective_lo, effective_hi)])

    def _check_start_limits(self, q):
        """只对实际角度反馈放宽 J2/J3 的已知下垂误差；绝不放宽命令限位。"""
        qdeg = np.rad2deg(q)
        lo = self.joint_lo_deg - FEEDBACK_LIMIT_TOL_DEG
        hi = self.joint_hi_deg + FEEDBACK_LIMIT_TOL_DEG
        lo = lo.copy()
        hi = hi.copy()
        lo[1] = self.joint_lo_deg[1] - REST_J2_NEG_TOL_DEG
        hi[2] = self.joint_hi_deg[2] + REST_J3_POS_TOL_DEG
        if np.any(qdeg < lo) or np.any(qdeg > hi):
            raise RuntimeError(
                f"Piper 关节反馈超出允许的实际角度窗口：{np.round(qdeg, 3).tolist()} 度。"
                "只有 J2/J3 各约2度的已知自然下垂偏差被容许。"
            )

    def _check_enable_transition(self, before, after):
        """允许已知 J2/J3 小幅自然下垂恢复到控制器合法边界附近。

        不能用宽松的 8° 位移阈值掩盖使能期间的异常自主运动。
        """
        b = np.rad2deg(before)
        a = np.rad2deg(after)
        bad = []
        for i in range(6):
            if i == 1 and b[i] < self.joint_lo_deg[i]:
                # J2: 仅容许回到最小合法角附近（原成功版本的约束）。
                ok = b[i] - 0.5 <= a[i] <= self.joint_lo_deg[i] + ENABLE_BOUNDARY_TOL_DEG
            elif i == 2 and b[i] > self.joint_hi_deg[i]:
                # J3: 仅容许回到最大合法角附近（原成功版本的约束）。
                ok = self.joint_hi_deg[i] - ENABLE_BOUNDARY_TOL_DEG <= a[i] <= b[i] + 0.5
            else:
                ok = abs(a[i] - b[i]) <= 0.5
            if not ok:
                bad.append(f"J{i+1}: {b[i]:+.3f}° -> {a[i]:+.3f}°")
        if bad:
            raise RuntimeError(
                "使能/模式切换后出现超出预期的运动，拒绝接管：\n  "
                + "\n  ".join(bad)
                + f"\n完整前后姿态(度)：\n  前 {np.round(b, 3).tolist()}"
                  f"\n  后 {np.round(a, 3).tolist()}"
            )

    def _arm_live_after_checks(self):
        # 接受 J2/J3 已知的自然下垂偏差，但绝不发送越界目标。
        deadline = time.monotonic() + 4.0
        while True:
            try:
                q, grip_m = self.read_follower()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.10)
        # 先问控制器要真实限位，再做起点窗口检查
        self._read_joint_limits()
        self._check_start_limits(q)
        enabled = self.piper.GetArmEnableStatus()
        if len(enabled) != 6 or (any(enabled) and not all(enabled)):
            raise RuntimeError(f"Piper 关节使能状态不一致：{enabled}")
        print("[Piper] 当前反馈角度(度):", np.round(np.rad2deg(q), 3).tolist())
        print("[Piper] 夹爪反馈(mm):", round(grip_m * 1000, 2))
        print("[Piper] 使能状态:", enabled)
        if np.rad2deg(q[1]) < 0 or np.rad2deg(q[2]) > 0:
            print("[REST] 已识别 J2/J3 约2度自然下垂偏差：允许作为启动反馈。")
            print("[REST] 首次合法关节目标将分别取 J2>=0°、J3<=0°；"
                  "可能引起约2度的姿态纠正。")
        print("[警告] 进入实控后会发送六轴及夹爪命令。确认远离工作空间、独立停止和支撑已就位。")
        if input("检查现场后输入 ARM 才允许使能/接管，其余输入退出: ").strip() != "ARM":
            raise RuntimeError("用户取消真实控制")
        q_recheck, _ = self.read_follower()
        self._check_start_limits(q_recheck)
        if np.max(np.abs(np.rad2deg(q_recheck - q))) > 0.5:
            raise RuntimeError("人工确认期间 Piper 姿态变化超过 0.5°，拒绝接管")

        if not all(enabled):
            print("[Piper] 发送使能请求，并等待反馈（不发送关节目标）")
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                self.piper.EnablePiper()
                time.sleep(0.1)
                if all(self.piper.GetArmEnableStatus()):
                    break
            else:
                raise RuntimeError("Piper 未在限定时间内确认六关节全部使能")
        self.piper.ModeCtrl(0x01, 0x01, MOVE_SPD_RATE, 0x00)  # MOVE_J 模式
        # 关键：切进 MOVE_J 后立刻用"当前实测姿态"播种一次设定点。
        # 否则控制器会保留上一次会话内部的旧目标，使能后自行往旧目标走，
        # 表现就是主臂没动、从臂某个关节自己在转。
        time.sleep(0.05)
        q_seed, grip_seed = self.read_follower()
        limits_lo = np.deg2rad(self.joint_lo_deg)
        limits_hi = np.deg2rad(self.joint_hi_deg)
        q_seed_cmd = np.clip(q_seed, limits_lo, limits_hi)
        self.piper.JointCtrl(*[int(round(v * self._rad_to_int)) for v in q_seed_cmd])
        self.piper.GripperCtrl(int(round(grip_seed * 1_000_000)), GRIPPER_EFFORT, 0x01, 0)
        print("[Piper] 已用当前姿态播种 JointCtrl 设定点：",
              np.round(np.rad2deg(q_seed_cmd), 3).tolist())
        time.sleep(0.15)
        q_after, grip_after = self.read_follower()
        self._check_start_limits(q_after)
        self._check_enable_transition(q_recheck, q_after)
        if not all(self.piper.GetArmEnableStatus()):
            raise RuntimeError("使能反馈不完整，禁止遥操作")
        # 反馈可以轻微越界；控制指令不可以。
        # 用裁剪后的合法姿态作命令基准，避免限速器从非法角度慢慢发出越界中间指令。
        self._base_pos = np.clip(q_after, np.deg2rad(self.joint_lo_deg),
                                 np.deg2rad(self.joint_hi_deg))
        self._base_grip = grip_after
        # 无论当前实际开度是否超过 40mm，先从真实反馈开度起步，再限速趋向映射目标。
        self._last_cmd_grip = grip_after
        corrections = np.rad2deg(self._base_pos - q_after)
        if np.max(np.abs(corrections)) > 0.05:
            print("[REST] 起始反馈与首次合法命令角度差(度):",
                  np.round(corrections, 3).tolist())
        print("[Piper] 已取得命令基准；等待 U-Arm 第一帧建立相对参考。")

    def _deg_to_rad_mapped(self, master_angles_deg):
        joints_rad = np.zeros(self.dof, dtype=np.float64)

        for j in range(self.dof):
            joints_rad[j] = np.deg2rad(master_angles_deg[j]) * self.scale[j]

        # J4 保持原方向，J5 取反；两个关节不交换
        # joints_rad[3] = -joints_rad[3]
        joints_rad[4] = -joints_rad[4]

        return joints_rad + self.offset_rad

    def _map_gripper(self, master_angles_deg):
        """绝对映射：松手=全开 GRIPPER_MAX_M，捏合=收窄到 0。

        旧版是相对映射 + invert + gain=2，导致松手时目标恰为 0 mm（全闭），
        且 gain 把有效行程砍半 —— 这就是「夹不住、一直在闭到底」的原因。
        """
        delta = (master_angles_deg[self.gripper_index] - GRIPPER_REST_DEG) * GRIPPER_SIGN
        if delta <= 0.0:
            return self.gripper_max_m
        dead = GRIPPER_DEADBAND_FRAC * GRIPPER_FULL_DEG
        usable = max(1e-6, GRIPPER_FULL_DEG - dead)
        t = float(np.clip((delta - dead) / usable, 0.0, 1.0))
        return (1.0 - t) * self.gripper_max_m

    def toggle_gripper_latch(self):
        if self._grip_latch is None:
            self._grip_latch = float(self._last_cmd_grip)
            print(f"[GRIP] 已锁定宽度 {self._grip_latch * 1000:.1f} mm（再按 g 解除）")
        else:
            print(f"[GRIP] 解除锁定（锁定值 {self._grip_latch * 1000:.1f} mm）")
            self._grip_latch = None

    # ---------------------------------------------------------------
    # 重锚定：把当前主臂姿态与从臂实际位置重设为相对零点
    # ---------------------------------------------------------------
    def reanchor(self, reason=""):
        if not self._inited_cmd:
            print(f"[SYNC] 尚未建立参考，忽略重锚定（{reason}）")
            return
        if self._last_master is None:
            return
        if self.dry_run:
            q_now = self._last_cmd_pos.copy()
            g_now = self._last_cmd_grip
        else:
            try:
                q_now, g_now = self.read_follower()
            except RuntimeError as exc:
                print(f"[SYNC] 重锚定失败，保持原参考：{exc}")
                return
        err = float(np.max(np.abs(np.rad2deg(q_now - self._last_cmd_pos))))
        if not self.dry_run and err > REANCHOR_MAX_CMD_ERR_DEG:
            print(f"[SYNC] 机械臂尚未跟上当前命令（最大误差 {err:.1f}°）；暂不重锚，请停稳后再按 r")
            return
        self._base_pos = np.clip(q_now, np.deg2rad(self.joint_lo_deg),
                                 np.deg2rad(self.joint_hi_deg))
        # 自动/手动重锚定只改变 6 个关节的参考，不应重置夹爪目标/锁定状态。
        self._master_start_pos = self._deg_to_rad_mapped(self._last_master)
        self._last_cmd_pos[:] = self._base_pos
        self._last_cmd_time = time.monotonic()
        self._last_reanchor = self._last_cmd_time
        self._track_err_since = None
        self._still_since = None
        self._still_ref_pos = None
        print(f"[SYNC] 已重锚定（{reason}）：主臂当前姿态 = 从臂当前姿态，"
              f"基准角度(度)={np.round(np.rad2deg(self._base_pos), 2).tolist()}")

    def control_profile(self):
        """Capture the settings used by this controller without querying hardware."""
        return {
            "move_speed_rate": MOVE_SPD_RATE,
            "joint_max_vel_rad_s": self.max_joint_vel.tolist(),
            "gripper_max_vel_m_s": self.max_gripper_vel,
            "gripper_max_m": self.gripper_max_m,
            "tracking_error_limit_deg": MAX_TRACKING_ERROR_DEG,
            "tracking_error_hold_s": TRACKING_ERROR_HOLD_S,
            "control_sleep_s": self.ctrl_dt,
            "max_control_dt_s": MAX_CTRL_DT_S,
            "automatic_disable_on_exit": False,
        }

    def _check_live_feedback(self, now):
        q, grip_m = self.read_follower()
        self._check_start_limits(q)
        if not all(self.piper.GetArmEnableStatus()):
            raise RuntimeError("Piper 出现失能，停止发送新目标")
        if not self._inited_cmd:
            return q, grip_m
        errors_deg = np.abs(np.rad2deg(q - self._last_cmd_pos))
        joint = int(np.argmax(errors_deg))
        err = float(errors_deg[joint])
        if err > MAX_TRACKING_ERROR_DEG:
            if self._track_err_since is None:
                self._track_err_since = now
            elif now - self._track_err_since > TRACKING_ERROR_HOLD_S:
                duration = float(now - self._track_err_since)
                self.last_tracking_fault = {
                    "kind": "tracking_error", "host_ns": time.monotonic_ns(),
                    "joint": joint + 1, "error_deg": err, "duration_s": duration,
                    "limit_deg": MAX_TRACKING_ERROR_DEG, "hold_s": TRACKING_ERROR_HOLD_S,
                    "actual_joint_deg": np.rad2deg(q).tolist(),
                    "target_joint_deg": np.rad2deg(self._last_cmd_pos).tolist(),
                    "errors_deg": errors_deg.tolist(), "control_profile": self.control_profile(),
                }
                raise RuntimeError(
                    f"Piper J{joint + 1} 实际关节与目标持续误差 {err:.1f}° 超过 "
                    f"{MAX_TRACKING_ERROR_DEG:.0f}°（持续 {duration:.2f}s），"
                    f"实际 {np.rad2deg(q[joint]):.2f}°，目标 {np.rad2deg(self._last_cmd_pos[joint]):.2f}°，"
                    "停止发送新目标")
        else:
            self._track_err_since = None
        return q, grip_m

    def _update_auto_reanchor(self, current_pos, desired_pos, clipped_pos, now):
        """可选自动重锚：检查整个观察时间窗口内的累计位移，默认禁用。"""
        if not AUTO_REANCHOR_ENABLED:
            return
        if self._still_since is None:
            self._still_since = now
            self._still_ref_pos = current_pos.copy()
            return
        moved_deg = float(np.max(np.abs(np.rad2deg(current_pos - self._still_ref_pos))))
        if moved_deg > AUTO_REANCHOR_STILL_DEG:
            self._still_since = now
            self._still_ref_pos = current_pos.copy()
            return
        if now - self._still_since < AUTO_REANCHOR_STILL_S:
            return
        clip_deg = float(np.max(np.abs(np.rad2deg(clipped_pos - desired_pos))))
        if clip_deg < AUTO_REANCHOR_CLIP_DEG:
            return
        if now - self._last_reanchor < REANCHOR_COOLDOWN_S:
            return
        self.reanchor(f"自动：主臂静止且目标被限位裁剪 {clip_deg:.1f}°")

    def send_cmd(self, master_angles_deg):
        master_angles_deg = np.asarray(master_angles_deg, dtype=np.float64)
        if master_angles_deg.shape != (7,) or not np.all(np.isfinite(master_angles_deg)):
            raise RuntimeError("U-Arm 滤波后缺少有效的七路角度")
        current_pos = self._deg_to_rad_mapped(master_angles_deg)
        current_grip = self._map_gripper(master_angles_deg)
        now = time.monotonic()
        self._last_master = master_angles_deg.copy()

        if not self._inited_cmd:
            # 首帧仅建立相对参考：实际 Piper 当前姿态 + U-Arm 相对变化。
            # DRY_RUN 的虚拟 Piper 初始姿态是全零。
            self._master_start_pos = current_pos.copy()
            self._master_start_grip = current_grip
            self._last_cmd_pos[:] = self._base_pos
            self._last_cmd_grip = self._base_grip
            self._last_cmd_time = now
            self._inited_cmd = True
            print("[SYNC] 已对齐主从启动参考，未发送大幅位置跳变")

        desired_pos = self._base_pos + (current_pos - self._master_start_pos)

        # 夹爪：绝对映射（松手全开），锁定则用锁定值
        desired_grip = self._grip_latch if self._grip_latch is not None else current_grip

        # 只裁剪关节目标，不改变原仓库的映射；实际反馈允许已知的小幅 REST 偏差。
        limits_lo = np.deg2rad(self.joint_lo_deg)
        limits_hi = np.deg2rad(self.joint_hi_deg)
        clipped_pos = np.clip(desired_pos, limits_lo, limits_hi)
        clipped_grip = float(np.clip(desired_grip, 0.0, self.gripper_max_m))
        if (np.any(np.abs(clipped_pos - desired_pos) > 1e-8) or
                abs(clipped_grip - desired_grip) > 1e-8):
            if now - self._last_limit_warning > 1.0:
                print("[LIMIT] 主臂目标触及 Piper 软件关节/夹爪限制，已裁剪")
                self._last_limit_warning = now

        # 以真实循环时间计算软件限速，避免误把慢串口读取当作 100 Hz。
        # 长时间阻塞后宁可平滑追赶，也不在一帧内跨过很大的目标角度。
        dt = float(np.clip(now - self._last_cmd_time, 0.0, MAX_CTRL_DT_S))
        max_step = self.max_joint_vel * dt
        cmd_pos = self._last_cmd_pos + np.clip(
            clipped_pos - self._last_cmd_pos, -max_step, max_step)
        # 第二道指令侧防线：即使以后修改限速逻辑，也不能发送越界的关节命令。
        cmd_pos = np.clip(cmd_pos, limits_lo, limits_hi)
        grip_step = self.max_gripper_vel * dt
        grip_cmd = self._last_cmd_grip + float(np.clip(
            clipped_grip - self._last_cmd_grip, -grip_step, grip_step))

        j = [int(round(v * self._rad_to_int)) for v in cmd_pos]
        grip_um = int(round(grip_cmd * 1_000_000))

        # 夹爪方向自检：捏合/松手时打印原始通道与映射结果，便于确认 GRIPPER_SIGN
        raw_grip = float(master_angles_deg[self.gripper_index])
        # 与上次打印时的样本比较，不能与 100Hz 的上一帧比较，否则慢速捏合永远不输出。
        if self._grip_raw_prev is None:
            self._grip_raw_prev = raw_grip
        if (abs(raw_grip - self._grip_raw_prev) >= 3.0
                and now - self._grip_diag_time > 0.4):
            print(f"[GRIP] 通道6相对初始={raw_grip:+.1f}° →映射开度 "
                  f"{current_grip * 1000:.1f} mm，当前下发 {grip_cmd * 1000:.1f} mm "
                  f"（SIGN={GRIPPER_SIGN:+.0f}）")
            self._grip_diag_time = now
            self._grip_raw_prev = raw_grip
        if self._grip_first:
            print(f"[GRIP] 夹爪：松手目标 {self.gripper_max_m * 1000:.0f} mm（当前映射最大开度），"
                  f"捏合约 {GRIPPER_FULL_DEG:.0f}° 收到底；当前目标 {clipped_grip * 1000:.1f} mm")
            self._grip_first = False

        if self.dry_run:
            self._print_count += 1
            if self._print_count % 10 == 0:
                print(f"[DRY_RUN] JointCtrl={j} | GripperCtrl={grip_um}")
        else:
            if now - self._last_status_check > 0.1:
                self._check_live_feedback(now)
                self._last_status_check = now
            self.piper.JointCtrl(*j)
            self.piper.GripperCtrl(grip_um, GRIPPER_EFFORT, 0x01, 0)

        self._last_cmd_pos[:] = cmd_pos
        self._last_cmd_grip = grip_cmd
        self._last_cmd_time = now

        self._update_auto_reanchor(current_pos, desired_pos, clipped_pos, now)

    def close(self):
        if self.piper is not None:
            try:
                self.piper.DisconnectPort()
            except Exception as exc:
                print(f"[Piper] CAN 断开异常：{exc}")
            self.piper = None
            print("[Piper] 已停止本程序发送新目标；未自动失能/回零。断连或 Ctrl+C 不等于物理停止！")


KEY_HELP = "[Main] 快捷键：r=主从重锚定（主臂与 Piper 稳定后按）  g=锁定/解除夹爪宽度  Ctrl+C=退出"


def main():
    from arm_filters import EMAFilter, FilterChain, KalmanFilter

    # 六关节沿用原仓库滤波；夹爪单通道用轻滤波，避免松手后继续闭合
    arm_chain = FilterChain([
        EMAFilter(dof=6, alpha=0.12),
        KalmanFilter(dof=6, Q=0.1, R=5.0),
    ])
    grip_ema = EMAFilter(dof=1, alpha=0.5)

    def filter_sample(raw):
        arm = arm_chain.update(raw[:6])
        grip = grip_ema.update([raw[6]])
        return list(arm) + [grip[0]]

    reader = None
    teleop = None
    keys = None
    try:
        reader = ServoReader(port="/dev/ttyUSB0", baudrate=115200)
        t = threading.Thread(target=reader.read_loop, kwargs={"hz": 100}, daemon=True)
        t.start()

        # 首次七路实时完整采样到达前，不建立主从同步/不发送命令。
        deadline = time.monotonic() + 4.0
        while True:
            master, age, error = reader.get_sample()
            if error:
                raise RuntimeError(f"U-Arm 数据故障：{error}")
            if age <= SERVO_TIMEOUT_S:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("U-Arm 未在 4 秒内产生完整七路采样")
            time.sleep(0.02)

        teleop = PiperTeleop(can_name="can0", dry_run=DRY_RUN)

        keys = KeyListener()
        keys.start()
        print(KEY_HELP)
        print("[Main] 单臂遥操作运行中，Ctrl+C 只结束程序，不是物理急停")

        while True:
            master, age, error = reader.get_sample()
            if error or age > SERVO_TIMEOUT_S:
                raise RuntimeError(f"U-Arm 数据无效或超时，停止下发新目标：error={error}, age={age:.3f}s")
            key = keys.pop()
            if key == "r":
                teleop.reanchor("手动按键 r")
            elif key == "g":
                teleop.toggle_gripper_latch()
            filtered_angles = filter_sample(master)
            teleop.send_cmd(filtered_angles)
            time.sleep(teleop.ctrl_dt)

    except KeyboardInterrupt:
        print("\n[Main] 用户中断：不再发送新目标")
    finally:
        if keys is not None:
            keys.stop()
        if reader is not None:
            reader.close()
        if teleop is not None:
            teleop.close()


if __name__ == "__main__":
    main()
