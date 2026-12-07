# Catch-Rolling-Object-Demo
A demo about catching a rolling object in time. Dynamic robotic tasks, time aware.

在 Isaac Sim 里用固定 RGB-D 相机观测滚动物体，让 PiPER 在桌边夹住并抬起它。场景有苹果、鸡蛋、药瓶和杯子。

## Demo Video
<img width="640" height="360" alt="catch_object - Trim 00_00_00-00_00_30" src="https://github.com/user-attachments/assets/c0fd6717-093b-4b5d-8589-f6c59e8811e0" />

## 安装

需要 Linux、NVIDIA GPU、Isaac Sim 6.1 和 Python 3.10（含 `venv`）。在仓库目录执行以下命令，把 Isaac Sim 路径换成你的安装目录，也就是包含 `python.sh` 的目录。

```bash
./download_assets.sh
./setup_vision.sh
./setup_piper.sh /path/to/isaac-sim
```

脚本下载固定版本的 PiPER USD、Grounding DINO Tiny、SAM 2.1 Tiny 和松灵 SDK。模型会在本机 GPU 上推理。已有同样的视觉环境和模型时，可用 `ROLLING_PERCEPTION_ROOT` 指定包含 `envs/text_perception`、`models` 和 `third_party/sam2` 的目录。

## 运行

在 Isaac Sim 打开 `scene/RollingObjectCatch.usda`，允许执行本地场景脚本，然后点 **Play**。设置面板可从 **Window → Rolling-object catch** 打开。

- **Release object** 选择本轮物体，**Random** 则随机选。就绪后等 2–4 秒释放。
- 停止仿真时可以改 **Ramp slope** 和 **Base height offset**。点击 **Save settings** 应用。
- **Live observation** 窗口显示相机画面。绿框表示静止，红框和箭头显示运动和方向。点 **Stop** 后可开始下一轮。

也可在仓库目录启动命令行回合。

```bash
/path/to/isaac-sim/python.sh scripts/run.py --headless --slope-deg 15 --base-offset-m -0.2 --seed 8
```

## 实现与验证

Grounding DINO Tiny 按物体名称做全图检测，SAM 2.1 Tiny 更新掩膜。策略用掩膜内的深度估计运动和宽度，在距桌边 2 cm 的拦截线前预测闭爪时机。PiPER 通过松灵 SDK 和仿真 CAN 桥接执行，物体的 PhysX 状态用于独立评测。


PiPER USD 由 [AgileX agx_arm_sim](https://github.com/agilexrobotics/agx_arm_sim) 提供。道具取自 RoboClock 的 [Household B2 程序化场景](https://github.com/roboclockai/roboclock/blob/a6f49de91df59bfd51ddf803968d8dfaf1026a60/src/roboclock/envs/household/b2_x5/scene.py)，原始许可见 [RoboClock LICENSE](assets/roboclock/LICENSE)。
