# 墨奇 MZ-2501 V1.2「酒店捡垃圾」π0.5 数据集

四条通过原有抓取、抬升、投放和碰撞检查的 Isaac Sim 轨迹，共 1,564 个同步时刻。每条从 0 秒到 13 秒，以 30 Hz 采样 391 次。每个时刻都有头部、左腕、右腕 RGB，以及机器人状态和动作。指令是墨奇真机数据使用的「酒店捡垃圾」。

## 数据内容

| 目录或文件 | 用途 |
| --- | --- |
| `dataset/` | 墨奇 LeRobot v3 训练入口，含 Parquet、12 个 H.264 视频、episode/task 索引和归一化统计 |
| `actions23/{near,right,left,holdout}.npz` | 逐起点导出的未归一化动作。每个文件含 `action[391,50,23]`、`valid[391,50]` 和 `time_s[391]` |
| `verification/optimizer_step.json` 和 `verification/train.log` | 一次实际训练的 loss、梯度、参数变化和运行记录 |
| `verification/media_and_actions.json`、`verification/loader.json` | 全部视频帧和有效动作的核对结果，以及墨奇数据读取器在四条轨迹上的抽查 |
| `verification/*-physics.json` | 每条原始物理回合的抬升高度、双侧接触比例、桶碰撞检查等结果 |
| `verification/three_views.jpg` | 每回合在 0、4、7、10、13 秒的三路画面，由上至下为头、左腕、右腕 |
| `verification/camera_calibration.json` | 采用的三路相机内外参，来自原示范 episode 的标定记录 |

Parquet 保留墨奇预处理器需要的 64 维源记录。训练器在每个动作块起点固定底盘坐标系，取其后最多 50 个时刻的双臂 TCP 位姿和底盘目标。夹爪取对应动作时刻的指令。列顺序如下，平移用米，底盘偏航用弧度。

| 0 起算的列 | 含义 |
| --- | --- |
| 0 | 左夹爪开度指令，0 闭合，1 打开 |
| 1–9 | 左 TCP 的 x、y、z 和旋转矩阵前两列。旋转按列排列 r00、r10、r20、r01、r11、r21 |
| 10 | 右夹爪开度指令 |
| 11–19 | 右 TCP，同左侧顺序 |
| 20–22 | 底盘在块起点坐标系中的 x、y、yaw |

每个回合尾部超出实录范围的目标由 `valid=False` 标记，使用独立 NPZ 时按掩码取值。四个回合合计 73,100 个有效的「起点、未来步」配对，相邻窗口高度重叠。左右夹爪的观测开度从仿真滑块的位置换算，动作列保留控制指令，允许瓶子挡住手指导致两者不同。

## 复现一次参数更新

使用墨奇 LeRobot 的 `cf5bf6249b196eebb5a5d10c32e8c5565f9a7c51` 版本、Python 3.12 和 CUDA。Python 依赖版本见 `requirements.lock`。需要墨奇 LeRobot 源码、LeRobot 版 `pi05_base` 权重以及 PaliGemma tokenizer。下例给出验证机器 ali 上的路径，在其他环境中替换这些路径即可。

```bash
export PYTHONPATH=/mnt/data/cpfs/b5/yeqingda/lerobot-subtask-trajectory/src
export HF_HUB_CACHE=/mnt/data/cpfs/b5/.cache/huggingface/hub
export HF_HUB_OFFLINE=1
PYTHON=/mnt/workspace/zgx/omp/pi05-runtime/venv/bin/python
CHECKPOINT=/mnt/data/cpfs/b5/cjf/models/pi05_base
"$PYTHON" train_one_batch.py --checkpoint "$CHECKPOINT" --output "$PWD/run-001"
```

在解压后的包目录运行，输出目录需为新的路径。脚本校验数据与统计文件，调用墨奇训练入口 `lerobot.scripts.lerobot_train.main()`，读取一个 batch，对真实模型执行反向传播和 AdamW 更新。验证使用单卡 L20、batch size 1，冻结视觉语言主干，训练动作专家和投影层。前后哈希取自同一动作输出层。单步脚本保存数值验证记录。随包启动器使用 Accelerate 延后分配骨干网络参数，避免在这台机器上初始化权重时耗尽主存。随后由墨奇原训练器严格加载完整 checkpoint。

需要保存训练 checkpoint 时，通过下列命令生成常规训练配置。将 `STEPS` 设置为希望执行的步数。

```bash
"$PYTHON" prepare_train.py --checkpoint "$CHECKPOINT" --steps "$STEPS" \
  --batch-size 1 --config-dir "$PWD/config-run" --output "$PWD/train-run"
"$PYTHON" run_train.py --config_path="$PWD/config-run/train.json"
```

## 来源和适用范围

四条轨迹都由同一段示范、同一场景和同一只瓶子生成，位置分别为 near、right、left、holdout。holdout 是规划阶段留出的瓶位，本包将全部四条用于训练管线验收。机器人手臂和底盘按规划轨迹回放，右夹爪与瓶子的接触及释放来自 PhysX。原始轨迹为 20 Hz，导出时在同一条仿真时间线上插值到 30 Hz，重新渲染相机。每条视频保存真机训练裁剪区对应的 448×448 鱼眼图像，训练时关闭二次裁剪并缩放到 224×224。右腕能看到接近和搬起的瓶子，左腕随持桶的手运动。

仿真提供了连续的底盘位姿，因此使用仿真状态直接生成未来目标。归一化统计按这四条轨迹的全部有效目标重新计算。左手一直持桶，闭合事件的加权使用右夹爪通道。这些选择都在随包配置中。单步结果验证了训练链路，模型的真机抓取成功率和新场景泛化仍需独立测试。
