# Uarm-Piper

用单臂 U-Arm 遥操作 AgileX Piper，同时用顶部和腕部两台 Gemini 2 采集 RGB。数据采用 LeRobotDataset v3.0 格式，包含两路视频、六个关节与夹爪的反馈、控制目标和采样时间信息。

## 1. 下载并安装

以下命令在 Ubuntu 或 WSL 的 Ubuntu 终端执行，使用 Python 3.10。示例将仓库克隆到 `~/Uarm-Piper`。如果放在其他位置，将各段命令的 `cd` 改成自己的目录。

```bash
cd "$HOME"
git clone https://github.com/ChenHyz/Uarm-Piper.git

cd "$HOME/Uarm-Piper"
python3 -m venv .venv-teleop
source .venv-teleop/bin/activate
python -m pip install -r requirements.txt
bash piper_teleop/data_collect/lerobot_v3/setup_env.sh
```

`.venv-teleop` 用于遥操作、相机与采集。安装脚本创建 `.venv-lerobot`，供后台写入、回读和测试使用。采集脚本会自动启动写入进程。

## 2. 无硬件验证

录制一条 2 秒的合成数据。重复运行时，给录制和回读命令换用同一个新目录。

```bash
cd "$HOME/Uarm-Piper"
source .venv-teleop/bin/activate
python record_lerobot.py --mode=synthetic --root=outputs/SYNTHETIC_NOT_FOR_TRAINING/smoke --seconds=2
```

逐帧回读两路视频，检查时间和动作数据，并导出首帧预览。

```bash
cd "$HOME/Uarm-Piper"
source .venv-lerobot/bin/activate
python inspect_lerobot.py outputs/SYNTHETIC_NOT_FOR_TRAINING/smoke --all-frames --preview
python run_lerobot_tests.py --verbose
```

## 3. 配置硬件

| 设备 | 默认接口或配置 |
| --- | --- |
| U-Arm 主臂 | `/dev/ttyUSB0`，读取 7 路舵机 |
| AgileX Piper | `can0` |
| 顶部 Gemini 2 | `camera_0`，角色为 `top` |
| 腕部 Gemini 2 | `camera_1`，角色为 `wrist` |

可以用 `ls -l /dev/ttyUSB*` 查看串口，用 `ip -br link show type can` 查看 CAN 接口。使用 Gemini 2 时，在 `.venv-teleop` 中安装 Orbbec 的 `pyorbbecsdk2==2.1.3`。

首次配置时，复制相机模板，然后在 `camera.local.json` 填写两台相机的实际 `serial_number`。

```bash
cd "$HOME/Uarm-Piper"
cp piper_teleop/data_collect/lerobot_v3/config.json camera.local.json
```

用相机预检确认序列号、视角和帧率。此命令只打开相机，预览图片保存到 `outputs/camera_identity/`。

```bash
cd "$HOME/Uarm-Piper"
source .venv-teleop/bin/activate
python record_lerobot.py --mode=camera-only --config=camera.local.json \
  --root=outputs/unused --preflight-only --preview-dir=outputs/camera_identity
```

## 4. 单独运行遥操作

将主臂摆到合适的起始姿态，确认 Piper 工作区域和现场急停。启动后，现场输入 `ARM` 才允许使能或接管。

```bash
cd "$HOME/Uarm-Piper"
source .venv-teleop/bin/activate
cd piper_teleop
python piper_teleop_reviewed.py
```

`r` 重新对齐主从臂，`g` 锁定或解除夹爪，`Ctrl+C` 停止发送新目标。退出后机械臂可能仍处于使能状态。

## 5. 遥操作并采集

采集入口会启动同一套遥操作逻辑。先退出单独启动的遥操作进程，在交互终端运行以下命令，再按现场提示输入 `ARM`。

```bash
cd "$HOME/Uarm-Piper"
source .venv-teleop/bin/activate
python record_lerobot.py --mode=teleop --enable-motion --config=camera.local.json \
  --root=outputs/my_capture --repo-id=local/my_capture --task="将物体放入盒子"
```

| 按键 | 用途 |
| --- | --- |
| `e` | 开始录制一条示教 |
| `k` | 标记任务成功，录制继续 |
| `s` | 停止录制并保存，需先按 `k` |
| `d` | 舍弃当前未保存的示教 |
| `r` | 重新对齐主从臂 |
| `g` | 锁定或解除夹爪 |
| `q` | 正常退出并完成数据集写入 |

等终端显示「保存完成」后，可以按 `e` 录下一条，或按 `q` 结束本次采集。退出后机械臂可能仍处于使能状态。正常退出后，用相同参数加 `--resume` 可以继续向原目录录制。

## 6. 回读、质检和恢复

采完后逐帧检查真实数据，生成 `capture/quality.json` 和两路首帧预览。

```bash
cd "$HOME/Uarm-Piper"
source .venv-lerobot/bin/activate
python inspect_lerobot.py outputs/my_capture --require-trainable --preview
```

异常中断后，可以尝试验证已保存的数据并恢复到一个新目录。源目录作为原始记录保留。

```bash
cd "$HOME/Uarm-Piper"
source .venv-lerobot/bin/activate
python recover_lerobot.py outputs/my_capture --output=outputs/my_capture_recovered
```

录制的数据保存在 `--root` 指定的目录下。关节单位为弧度，夹爪开度单位为米。

| 目录 | 内容 |
| --- | --- |
| `data/` | Parquet 数据。 `observation.state` 是 Piper 实际反馈，`action` 是关节和夹爪的控制目标 |
| `videos/` | 两路 H.264 MP4，一个分片可包含多条示教 |
| `meta/` | 数据集、任务和示教的索引及元信息 |
| `capture/` | 相机配置、逐帧时间与指令记录、采集和质检摘要 |

## 仓库文件树

以下为仓库版本控制中的文件。运行后生成的环境、数据和本机配置保存在本地。

```text
Uarm-Piper/
├── .gitignore  # 排除本机配置、环境和采集输出
├── LICENSE  # 项目的 Apache 2.0 许可证
├── NOTICE  # 上游来源和第三方许可说明
├── README.md  # 中文安装与操作说明
├── inspect_lerobot.py  # 数据集回读与质检入口
├── licenses/
│   └── PIPER_SDK_MIT_LICENSE  # 内置 Piper SDK 的 MIT 许可证
├── piper_sdk/
│   ├── LICENSE  # SDK 原始许可证
│   └── piper_sdk/
│       ├── __init__.py  # 导出 SDK 公共接口
│       ├── can_activate.sh  # 配置并启用 CAN 接口
│       ├── hardware_port/
│       │   ├── __init__.py  # 导出 CAN 通信封装
│       │   ├── can_encapsulation.py  # 基础 SocketCAN 收发
│       │   └── can_encapsulation_v0_4_0.py  # 含状态码的 SocketCAN 收发
│       ├── interface/
│       │   ├── __init__.py  # 导出 Piper 控制接口
│       │   ├── interface_version.py  # 定义接口版本
│       │   ├── piper_interface.py  # SDK 早期控制接口
│       │   └── piper_interface_v2.py  # 当前遥操作使用的 V2 控制与反馈接口
│       ├── kinematics/
│       │   ├── __init__.py  # 运动学包入口
│       │   └── piper_fk.py  # 根据关节角计算 Piper 正运动学
│       ├── log/
│       │   └── __init__.py  # SDK 日志包入口
│       ├── piper_msgs/
│       │   ├── __init__.py  # SDK 消息包入口
│       │   └── msg_v2/
│       │       ├── __init__.py  # 导出 V2 消息类型
│       │       ├── arm_id_type_map.py  # 映射 CAN 帧 ID 和消息类型
│       │       ├── arm_messages.py  # 统一承载机械臂消息
│       │       ├── arm_msg_type.py  # 定义机械臂消息类型
│       │       ├── can_id.py  # 定义 CAN 帧 ID
│       │       ├── feedback/
│       │       │   ├── __init__.py  # 导出反馈消息
│       │       │   ├── arm_feedback_crash_protection_rating.py  # 碰撞保护等级反馈
│       │       │   ├── arm_feedback_current_end_vel_acc_param.py  # 末端速度与加速度参数反馈
│       │       │   ├── arm_feedback_current_motor_angle_limit_max_spd.py  # 电机角度限位和最大速度反馈
│       │       │   ├── arm_feedback_current_motor_max_acc_limit.py  # 电机最大加速度反馈
│       │       │   ├── arm_feedback_end_pose.py  # 末端位姿反馈
│       │       │   ├── arm_feedback_gripper.py  # 夹爪开度、力矩与状态反馈
│       │       │   ├── arm_feedback_gripper_teaching_param.py  # 夹爪示教参数反馈
│       │       │   ├── arm_feedback_high_spd.py  # 电机高速状态反馈
│       │       │   ├── arm_feedback_joint_states.py  # 六关节位置反馈
│       │       │   ├── arm_feedback_joint_vel_acc.py  # 关节速度与加速度反馈
│       │       │   ├── arm_feedback_low_spd.py  # 电机低速状态反馈
│       │       │   ├── arm_feedback_set_instruction_response.py  # 设置指令的执行应答
│       │       │   └── arm_feedback_status.py  # 机械臂运行状态与错误反馈
│       │       └── transmit/
│       │           ├── __init__.py  # 导出发送指令消息
│       │           ├── arm_circular_pattern.py  # 更新圆弧运动点位
│       │           ├── arm_crash_protection_rating_config.py  # 配置碰撞保护等级
│       │           ├── arm_end_vel_acc_param_config.py  # 配置末端速度与加速度
│       │           ├── arm_gripper_ctrl.py  # 夹爪控制指令
│       │           ├── arm_gripper_teaching_param_config.py  # 配置夹爪示教参数
│       │           ├── arm_joint_config.py  # 配置单关节参数
│       │           ├── arm_joint_ctrl.py  # 关节位置控制指令
│       │           ├── arm_joint_mit_ctrl.py  # 关节 MIT 模式控制指令
│       │           ├── arm_light_ctrl.py  # 指示灯控制指令
│       │           ├── arm_master_slave_config.py  # 配置主从联动
│       │           ├── arm_motion_ctrl_1.py  # 急停及轨迹等运动控制指令
│       │           ├── arm_motion_ctrl_2.py  # 配置运动模式与速度比例
│       │           ├── arm_motion_ctrl_cartesian.py  # 发送笛卡尔位姿目标
│       │           ├── arm_motor_angle_limit_max_spd_config.py  # 配置电机角度限位和最大速度
│       │           ├── arm_motor_enable_disable.py  # 电机使能与失能指令
│       │           ├── arm_param_enquiry_and_config.py  # 查询和配置机械臂参数
│       │           ├── arm_search_motor_max_angle_spd_acc_limit.py  # 查询电机限位参数
│       │           └── arm_set_instruction_response.py  # 设置指令的应答消息
│       ├── piper_param/
│       │   ├── __init__.py  # 导出参数管理接口
│       │   └── piper_param_manager.py  # 管理关节限位和夹爪范围等参数
│       ├── protocol/
│       │   ├── __init__.py  # 导出协议解析接口
│       │   ├── piper_protocol_base.py  # 定义协议解析基类和字节转换
│       │   └── protocol_v2/
│       │       ├── __init__.py  # 导出 V2 协议实现
│       │       └── piper_protocol_v2.py  # 编码控制帧并解析反馈帧
│       ├── utils/
│       │   ├── __init__.py  # 导出 SDK 通用工具
│       │   ├── fps.py  # 统计消息接收频率
│       │   ├── logger_mag.py  # 管理 SDK 日志
│       │   └── tf.py  # 转换欧拉角与四元数
│       └── version.py  # 定义 SDK 版本信息
├── piper_teleop/
│   ├── __init__.py  # 遥操作包入口
│   ├── arm_filters.py  # 关节与夹爪信号滤波
│   ├── data_collect/
│   │   ├── __init__.py  # 数据采集包入口
│   │   └── lerobot_v3/
│   │       ├── __init__.py  # LeRobot v3 采集包入口
│   │       ├── cache.py  # 隔离未提交的图像和时序缓存
│   │       ├── config.json  # 双相机序列号模板、分辨率与同步阈值
│   │       ├── core.py  # 事件缓冲、采样对齐和采集质量检查
│   │       ├── inspect.py  # 回读数据集、解码视频并生成质检报告
│   │       ├── progress.py  # 显示采集状态、条数与时长
│   │       ├── record.py  # 处理采集模式、按键和示教录制
│   │       ├── recover.py  # 复制并验证未正常收尾的数据集
│   │       ├── requirements-resolved.txt  # 写入环境的完整依赖版本
│   │       ├── requirements.txt  # 写入环境的核心依赖版本
│   │       ├── setup_env.sh  # 创建并安装独立的 LeRobot 写入环境
│   │       ├── sources.py  # 读取双相机并记录遥操作反馈与目标
│   │       ├── test_collection.py  # 测试采集、保存、续录和回读
│   │       ├── test_teleop_adapter.py  # 用模拟 SDK 测试限幅和动作记录
│   │       └── writer.py  # 在子进程中写入 LeRobotDataset
│   ├── disable.py  # 现场确认后对单臂和夹爪失能
│   └── piper_teleop_reviewed.py  # 单臂遥操作入口，处理映射、限位与反馈
├── record_lerobot.py  # 遥操作采集、相机预检与合成录制入口
├── recover_lerobot.py  # 数据集副本恢复入口
├── requirements.txt  # 遥操作与相机处理的 Python 依赖
└── run_lerobot_tests.py  # 无硬件测试入口
```

## 许可证与来源

项目许可和内置 Piper SDK 的归属见 [项目许可证](LICENSE)、[NOTICE](NOTICE) 和 [SDK MIT 许可证](licenses/PIPER_SDK_MIT_LICENSE)。文档组织参考 [Piper-Dual-Teleop 中文说明](https://github.com/ZhiruiLv/Piper-Dual-Teleop/blob/main/README_zh.md)。
