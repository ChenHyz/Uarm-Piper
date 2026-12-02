# Uarm-Piper

单臂 U-Arm 主臂遥操作 AgileX Piper，从顶部和腕部两台 Gemini 2 采集 RGB。录制使用 LeRobotDataset v3.0，含两路视频、六关节及夹爪反馈、SDK 指令目标和逐帧时序。

## 在 Ubuntu / WSL 中准备环境

在仓库根目录运行。建议使用 Python 3.10。

```bash
python3 -m venv .venv-teleop
source .venv-teleop/bin/activate
python -m pip install -r requirements.txt
bash piper_teleop/data_collect/lerobot_v3/setup_env.sh
```

使用 Gemini 2 时，还需在 `.venv-teleop` 中安装 Orbbec 的 `pyorbbecsdk2==2.1.3`。复制 [双相机配置模板](piper_teleop/data_collect/lerobot_v3/config.json) 到 `camera.local.json`，填写顶部和腕部相机的实际序列号。真机使用 `/dev/ttyUSB0` 和 `can0`。

## 验证和使用

无需硬件即可录制并回读一条合成数据。每次录制请选用新的输出目录。

```bash
.venv-teleop/bin/python record_lerobot.py --mode synthetic \
  --root outputs/SYNTHETIC_NOT_FOR_TRAINING/smoke --seconds 2
.venv-lerobot/bin/python inspect_lerobot.py outputs/SYNTHETIC_NOT_FOR_TRAINING/smoke --all-frames --preview
.venv-lerobot/bin/python run_lerobot_tests.py -v
```

`piper_teleop/piper_teleop_reviewed.py` 是单独遥操作入口。两路相机可先用 `record_lerobot.py --mode camera-only --preflight-only --root outputs/unused --config camera.local.json` 检查，增加 `--preview-dir outputs/camera_identity` 可导出标注序列号的预览。

真机采集前先确认 CAN、主臂和相机连接，并准备现场急停和支撑。采集入口在连接 Piper 后要求操作者输入 `ARM` 才允许接管或使能。

```bash
.venv-teleop/bin/python record_lerobot.py --mode teleop --enable-motion \
  --config camera.local.json --root outputs/my_capture --repo-id local/my_capture \
  --task "Pick up the object and place it into the box."
```

`e` 开始，`k` 标记成功，`s` 保存，`d` 舍弃，`r` 重锚定，`g` 锁定或解除夹爪，`q` 正常退出。退出会停止发送新目标，机械臂仍可能保持使能状态。正常退出后可用相同参数加 `--resume` 续录，`inspect_lerobot.py` 用于回读检查，`recover_lerobot.py` 可将可验证的未正常收尾数据集恢复到新目录。

项目与内置 SDK 的许可见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [SDK MIT 许可](licenses/PIPER_SDK_MIT_LICENSE)。
