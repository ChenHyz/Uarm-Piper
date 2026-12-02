
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Piper 单臂 + 夹爪失能"""

import sys
import time
from pathlib import Path

# 使用 Piper-Dual-Teleop 仓库自带 SDK
SDK_PATH = Path(__file__).resolve().parent.parent / "piper_sdk"
sys.path.insert(0, str(SDK_PATH))

from piper_sdk import C_PiperInterface_V2

piper = C_PiperInterface_V2("can0")


def get_status():
    """获取六关节和夹爪的实际使能状态。"""
    arm_msg = piper.GetArmLowSpdInfoMsgs()
    grip_msg = piper.GetArmGripperMsgs()

    now = time.time()

    for name, msg in [
        ("六关节", arm_msg),
        ("夹爪", grip_msg),
    ]:
        if (
            msg is None
            or msg.Hz <= 0
            or abs(now - msg.time_stamp) > 2.0
        ):
            raise RuntimeError(f"{name}反馈异常或过期")

    joints = list(piper.GetArmEnableStatus())
    if len(joints) != 6:
        raise RuntimeError("六关节状态数量异常")

    gripper = bool(
        grip_msg.gripper_state.foc_status.driver_enable_status
    )

    return joints, gripper


def main():
    print("[Piper] 连接 can0 ...")
    piper.ConnectPort()

    try:
        time.sleep(1.0)

        joints, gripper = get_status()

        print("六关节使能:", joints)
        print("夹爪使能:", gripper)

        if not any(joints) and not gripper:
            print("[Piper] 六关节和夹爪均已失能")
            return

        confirm = input(
            "确认机械臂有支撑、夹爪物品已安置，"
            "输入 DISABLE 执行失能: "
        ).strip()

        if confirm != "DISABLE":
            print("[Piper] 已取消")
            return

        for i in range(10):

            # 六关节失能
            if any(joints):
                piper.DisablePiper()

            # 夹爪单独失能
            if gripper:
                piper.GripperCtrl(0, 0, 0x00, 0)

            time.sleep(0.3)

            joints, gripper = get_status()

            print(
                f"[第 {i + 1} 次检查] "
                f"六关节={joints}, 夹爪={gripper}"
            )

            if not any(joints) and not gripper:
                print("\n成功：Piper 六关节和夹爪全部失能")
                return

        print("\n警告：未能确认全部失能，请检查设备反馈")

    finally:
        disconnect = getattr(piper, "DisconnectPort", None)
        if callable(disconnect):
            disconnect()
        print("[Piper] 通信已关闭")


if __name__ == "__main__":
    main()
