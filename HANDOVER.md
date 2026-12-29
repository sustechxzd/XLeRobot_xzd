# XLeRobot 项目交接文档

更新于 2026-12-29，基于实验机目录 `/home/dong/my_ws/XLeRobot`。项目根目录没有 Git 元数据，无法关联主项目提交号。下文行号对应本次快照。

## 1. 接手先看这里

本机的主要工作流是用 Pico 双手柄遥控双臂和两轮底盘，采集 LeRobot 数据，在本地工作台审核、查看视频或执行实机回放。另有两条实验流程，分别用于 DAgger 策略纠错和葡萄检测。葡萄检测的终点是确认发现目标或请求人工接管，未实现自主抓取。

**第一次接手建议只启动工作台、查看已有数据。** 启动录制和手动接管都会让双臂、头部恢复姿态。实机回放和 Agent 换视角还会驱动底盘。先确认现场有人值守、硬件急停可用、机器人周围及行进路径已清空，再进入这些模式。网页停止按钮不能代替硬件急停。

| 本次核验项目 | 结果 |
| --- | --- |
| 本地工作台 | 临时端口启动成功，`/`、`/status`、`/takeover`、`/agent` 均返回 HTTP 200，初始状态为 `idle`，核验后已关闭 |
| 回放库 | 可索引 8 个移动数据集、41 个回合。未逐段解码视频 |
| Agent 指定动作 | 第 0 回合通过离线动作检查，1003 帧 × 14 维 |
| 自动化测试 | 23 项通过，1 项编码配置断言失败，见第 6 节 |
| 尚待现场验收 | 三路相机、Pico 追踪、实际运动、采集落盘、策略推理、SAM 3 推理及外部 API 调用 |

## 2. 在原实验机启动

以下命令均在项目根目录执行。使用本机已安装的 Conda 环境。普通启动脚本调用当前 PATH 下的 Python，DAgger 单独选择解释器。

```bash
cd /home/dong/my_ws/XLeRobot
source /home/dong/miniconda3/etc/profile.d/conda.sh
conda activate xlerobot_v312
python -c 'import sys, lerobot; print(sys.executable, lerobot.__file__)'
bash launch_recording_mobile.sh --web
```

用实验机浏览器打开 [本地工作台](http://127.0.0.1:8765/)，查看[状态 JSON](http://127.0.0.1:8765/status)。新启动的空闲服务应显示 `phase=idle`。可以在回放库中查看已有视频，先不要执行实机回放。结束时先停止当前任务，等到空闲后在服务终端按 Ctrl+C。

- 若端口占用，先查现有服务是否正在控制机器人。仅需更换页面端口时使用 `bash launch_recording_mobile.sh --web --port 8766`。多个服务进程无法协调硬件占用。
- 电脑工作台只监听 127.0.0.1。Pico 使用录制或接管时显示的 `https://<实验机局域网IP>:8443`，WebSocket 端口为 8442。两台设备应位于可互通的受信任网络。检查证书及防火墙配置，勿将服务暴露到公网。
- 入口见 `launch_recording_mobile.sh:3-8`、`software/recording_web/server.py:272-284,304-318` 和 `XLeVR/config.yaml:1-4`。

## 3. 真机采集与验收

### 3.1 先核对设备、校准和起姿

```bash
ls -l /dev/serial/by-id/ /dev/v4l/by-id/ /dev/v4l/by-path/
ls -l ~/.cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/
ls -lt config/original_state/
df -h XLeVR
```

| 核对项 | 本机约定与故障处理 |
| --- | --- |
| 串口 | 左臂和头部对应序列号 `5B79018582`，右臂和底盘对应 `5B8E113983`。只识别到一块会报错，两块都未识别会回退到 `/dev/ttyACM0`、`/dev/ttyACM1`。换机后先核对接线和映射。权限异常时核对报错列出的设备，再按提示处理 |
| 相机 | 头部、左腕、右腕三路。先在工作台单独预览，遮挡各镜头确认画面与名称一致，再停止预览。无图先查 USB、设备路径及其他占用进程 |
| 舵机校准 | 机器人 ID 为 `my_xlerobot_2wheels_lab`，对应上述校准目录下的同名 JSON。Web 模式复用已有校准。更换机器人后需重新核对校准 |
| 初始姿态 | 本机文件为 `config/original_state/arms_and_head_20260915_222213.json`。按显式参数、环境变量 `XLEROBOT_ORIGINAL_STATE`、修改时间最新的 JSON 依次选择。复制文件会改变选择结果 |

代码位置见 `software/examples/8_vr_teleop_with_dataset_recording_mobile.py:105-122,227-246`、`software/src/robots/xlerobot_2wheels/config_xlerobot_2wheels.py:54-68,136-137` 和 `software/src/robots/xlerobot_2wheels/original_state.py:82-98`。

需要固定起姿时，在启动服务前设置下列变量。Web 的 `--initial-state` 仅传给录制分支，手动接管使用默认解析逻辑，见 `software/recording_web/worker.py:124-134`。

```bash
export XLEROBOT_ORIGINAL_STATE="$PWD/config/original_state/arms_and_head_20260915_222213.json"
```

### 3.2 录制一个短回合

1. 工作台默认 110 回合，每回合最长 60 秒。首次验收改成 **1 回合、5 秒**，明确填写任务描述。留空会沿用把红色饮料移到右侧桌面的任务。
2. 现场确认后启动录制，观察复位，按页面提示用 Pico 连接。双手追踪就绪后会开始采集，保持关注页面状态。
3. 普通录制时左手 X 提前结束，左手 Y 直接丢弃重录。进入审核阶段后右手 A 保留，右手 B 丢弃。也可用工作台结束和审核。未确认的回合在退出时会丢弃。
4. 等待保存完成，确认新目录下有 `meta/info.json`、`data/` 和 `videos/`。回放库应能找到新回合，核对任务文本、帧数、三路画面和动作时间线。5 秒录满约 150 帧。
5. 接管入口为 [手动接管](http://127.0.0.1:8765/takeover)。该模式启动遥控，不创建训练数据集。

**数据外发差异**　Web 移动录制关闭自动上传。直接运行移动 RGB 或基础录制脚本时，全部回合完成后会尝试上传至 Hugging Face Hub。运行前核对目标仓库、登录账号和数据授权。普通采集优先使用 Web。

实现见 `software/recording_web/index.html:175-177,334`、`software/examples/8_vr_teleop_with_dataset_recording.py:129-153,775-807,915-926` 和 `software/examples/8_vr_teleop_with_dataset_recording_mobile.py:267-289`。

## 4. 数据、回放与实验功能

### 数据目录及只读检查

VR 初始化会切换工作目录，见 `XLeVR/vr_monitor.py:23-35`。移动 RGB 输出在 `XLeVR/my_dataset_mobile_<时间戳>/`，深度版在 `XLeVR/my_dataset_mobile_depth_<时间戳>/`。移动 RGB 的 `action` 和 `observation.state` 均按左臂 6 维、右臂 6 维、底盘 `x.vel` 和 `theta.vel` 排列，采样率 30 Hz。头部有画面，头部电机不写入这 14 维。见 `software/examples/8_vr_teleop_with_dataset_recording_mobile.py:125-151`。

以下命令只读取本地数据，不连接设备。统计值会随数据增删变化。

```bash
python - <<'PY'
from pathlib import Path
from software.recording_web import replay, motion, grape_agent
root = Path("XLeVR").resolve()
library, _ = replay.scan(root)
print("数据集", len(library), "回合", sum(len(d["episodes"]) for d in library))
print("Agent 动作形状", motion.load_episode(root, grape_agent.DATASET, grape_agent.EPISODE).shape)
PY
```

回放库只扫描符合命名规则的移动目录，跳过软链接、空数据、缺少动作或无可用视频的回合。找不到录制时先核对 `meta/episodes/` 里的 Parquet 索引与实际分片路径。DAgger 和手动更名的数据集可能不显示。见 `software/recording_web/replay.py:13,28-71`。修复或裁剪前备份完整目录，保留元数据、动作和视频之间的对应关系。

### 实机回放

实机回放会执行记录的目标值。仅接受 30 Hz、1 至 1800 帧且动作字段顺序匹配的本地回合，速度可选 0.5 倍或 1 倍。程序会检查帧连续性、数值范围、关节跳变、校准、模式、扭矩和首帧偏差。校验失败时先查起姿、设备和数据来源，勿放宽阈值强行运行。控制页应保持前台，心跳超时为 0.6 秒。底盘按历史指令运动，现场障碍和起点变化需人工判断。见 `software/recording_web/motion.py:15-50,92-111`。

### 葡萄检测 Agent

打开 [Agent 页面](http://127.0.0.1:8765/agent)。头部相机采一张新图，本地 SAM 3 检测葡萄。发现即结束。首次未发现时可执行一次固定换视角动作，再检测一次，仍未发现则请求人工接管。设备、网络或推理异常也会转人工。默认移动前等待确认，首次验收保留此设置。

- **固定依赖**为 `XLeVR/my_dataset_mobile_1798545905.9126866/` 的第 0 回合。清理历史采集时保留整个目录。页面提示该动作累计约 1 米、转向约 523°，执行前核对场地和起点。
- 本地推理依赖 CUDA、同级目录 `../sam3/` 的源码、项目内 `sam3/checkpoints/sam3.pt` 和 `outputs/sam3_grapes_ef_0im50/deps/`。清理 outputs 会影响该功能。区分大小写的 `SAM3/` 目录在本机为空。
- 调度器通过 GPTsAPI 调用外部模型，读取根目录 `gptsapi_apikey.txt`。分割图像在本地处理，调度记录会发往外部服务。接手人需单独配置授权密钥。

见 `software/recording_web/grape_agent.py:9-24,32-63,148-185`、`software/recording_web/grape_vision.py:9-20,45-55` 和 `software/recording_web/agent.html:111-123`。

### 其他启动入口

以下脚本均涉及真机，运行前先结束已有控制会话。

| 命令 | 用途 |
| --- | --- |
| `bash launch_recording_mobile.sh` | 命令行移动 RGB 录制 |
| `bash launch_recording_mobile_depth.sh` | 移动 RGB-D 录制，先核对深度相机及驱动 |
| `bash launch_recording_stable.sh` | 基础 RGB 录制 |
| `bash launch_dagger.sh` | 移动策略纠错，脚本指定 20 回合、5 秒环境重置时间及外部训练检查点 |

**DAgger 按键与普通录制不同。** 初始暂停，右 A 在暂停与自主执行间切换，右 B 在暂停与人工纠错间切换。左 X 确认保存，左 Y 丢弃。默认只录纠错窗口，`--record-autonomous` 可加入自主帧和干预标志。当前启动器未透传命令行参数，需要改启动配置或直接调用 Python 入口。输出为 `XLeVR/my_dataset_dagger_<时间戳>/`。见 `launch_dagger.sh:4-14` 和 `software/examples/8_vr_teleop_with_dataset_recording_dagger.py:3-21,644-656`。

## 5. 维护与迁移

| 维护内容 | 入口 |
| --- | --- |
| 工作台页面、状态和子进程 | `software/recording_web/index.html:175`、`server.py:24-83`、`worker.py:99-134`。服务端启动独立子进程执行预览、录制、接管、回放或 Agent |
| 硬件、标定和底盘 | `software/src/robots/xlerobot_2wheels/`。可参考该目录 README。姿态采集工具为 `scripts/record_original_state.py:17` |
| VR 连接 | `XLeVR/vr_monitor.py:23-35`、`XLeVR/config.yaml:1-4`、`XLeVR/web-ui/` |
| 数据处理 | `scripts/` 下有相机路径修复、视频缩放、头部维度移除和训练损失绘图工具 |
| 其他资源 | `README_CN.md` 为项目总览，`hardware/` 为硬件资料，`xlerobot/` 为 URDF 与模型，`simulation/` 含 Isaac Sim、ManiSkill、MuJoCo。独立的 `web_control/` 与本文的录制工作台入口不同 |

迁移时按以下顺序核对。

1. **保留环境和外部源码。** 本机 Python 3.12.14、LeRobot 0.6.0、PyTorch 2.11.0+cu128、NumPy 2.2.6、aiohttp 3.14.3、PyAV 15.1.0。LeRobot 实际从 `/home/dong/my_ws/lerobot/src/lerobot/` 导入。保留该源码版本及本地改动，仅凭 `XLeVR/requirements.txt` 无法还原工作台。可在原机用 `conda env export -n xlerobot_v312` 查看环境清单，分享前检查本地路径和私有源。
2. **修正绝对路径。** 核对 `XLeVR/vr_monitor.py:23` 的工作目录，以及 `launch_dagger.sh:5-10` 的解释器和模型目录。本机检查点内可见模型、预处理和后处理文件，迁移时保留整套文件。
3. **分开移交数据和凭据。** 本机 `XLeVR/` 约 5.6 GB，包含源码、历史数据和 TLS 文件。备份时区分用途。不得把 `gptsapi_apikey.txt`、`XLeVR/key.pem` 或账号令牌放入公开代码包。新主机单独配置证书和密钥。另行备份对应实机的校准文件、姿态配置、底盘配置及 Agent 依赖。
4. **重做验收。** 依次核对 Python 导入来源、离线测试、回放库、页面、相机预览和短回合。最后单独验收实机回放、DAgger 和 Agent，记录设备、配置、数据集名及异常。

## 6. 测试基线与待办

本机 Conda 环境没有预装 pytest。本次用临时目录加载 pytest 9.2.0，保留环境中的 packaging 25.0。可用下列命令复测，临时安装需要访问 Python 包源。

```bash
test_deps=$(mktemp -d)
python -m pip install --target "$test_deps" 'pytest==9.2.0' 'packaging==25.0'
PYTHONPATH="$test_deps${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q software/tests
```

- **已知失败**　`software/tests/test_dagger_mobile.py:122-125` 的 `test_rgb_encoder_does_not_force_nvenc` 期望 `libsvtav1`，而 `software/examples/8_vr_teleop_with_dataset_recording.py:175-189` 明确选择 CPU H.264。两次测试结果一致。先核对训练读取和浏览器播放需求，再统一测试与实现。本次保留原样。
- **优先现场验收**　完成第 3 节短回合，确认新视频可解码、保留与丢弃行为正确，记录实际设备和日志。离线通过无法证明实机轨迹适合当前场地。
- **后续维护**　将本机路径与 Agent 固定回合改成可配置项，补充可复现的依赖清单。交接时另行登记硬件负责人、数据备份位置和模型版本，当前目录无法确认这些信息。
