# 在墨奇 MZ-2501 V1.2 上跑 π0.5 捡瓶子

建议先复现墨奇已有的「酒店捡垃圾」基线。π0.5 看相机画面、机器人当前姿态和一句任务指令，给出接下来一小段动作。墨奇的全身控制器 WBC 再把手、夹爪和底盘的目标变成真机动作。

## 先找哪个模型

李吉祥的《VLA-Mobile → WBC 端侧推理流程》第 5 节给出了「酒店捡垃圾」和 `pick up litter from the ground` 两个示例指令，任务注册名为 `MoRA`。第 7.17 节明确引用了路径末尾为 `…_b1793_package/MoRA` 的模型包，目录名包含 `ground_trash` 和 `pi05_mobile23_chunk_reference`。这是可用于向维护同事定位交付物的具体线索。`MoRA` 是该配置里的任务名，实际运行的模型要以版本目录、清单和加载日志为准。未连接目标机器人，无法确认此包仍在、是最新版本或适配某台 V1.2。 [任务示例](https://morphicrobot.feishu.cn/wiki/GNgawPBUXixFR8kplFycVURMnLf#doxcnnidqmqCGAUA1p6PQHnqiLd) · [b1793 模型包引用](https://morphicrobot.feishu.cn/wiki/GNgawPBUXixFR8kplFycVURMnLf#L6qmdsChmopJHcxdXtzcwSxInlb) · [模型加载核对](https://bytedance.feishu.cn/docx/FEped9Bb3oeVktx86LmcUoyPnib#doxcnEOsZ2r0IGl1EKG24Wdw4Rg)

可直接向维护同事索取以下信息。

> 我想在 MZ-2501 V1.2 上复现「酒店捡垃圾」。请给我目前验过的 π0.5 模型包完整目录（文档里看到 `b1793`，也可以给它的已验证后继版本）、对应的 Orin/RK 软件版本和 `model_node` 版本、任务名和实际 prompt，以及首跑的初始姿态、地图/定位条件、瓶子和桶的摆法。如果是上位机方案，也请给对应的 checkpoint、推理代码版本和配置。

## 按手头的文件选路线

| 手上已有的东西 | 该怎么做 |
| --- | --- |
| 墨奇验过的 Orin 模型包 | 拿运行目录（常见为 `*_deploy`）及匹配的 `model_node` 信息。目录应含配置、清单、引擎、tokenizer 和模型所需的统计及缓存。板上节点兼容时可直接使用现有节点。 |
| 墨奇训练出的 checkpoint | 先按 checkpoint 所用分支和动作定义选导出链。12 月 4 日指南给出了 `mobile64-chunk-reference-23d-eef-export-deploy` 这条特定链路。匹配时，它负责 ONNX 导出、目标 Orin 的 TensorRT 构建、打包和相应的 ARM64 节点构建，产物可以交付到 H20。已导出的原始 TensorRT 文件可按指南用 `orin-model-package` 整理。 |
| 已验证的上位机版本 | 在外部 GPU 机器运行对应的推理程序，用墨奇配套接口连接 WBC。李吉祥文档第 1 节记录了 23D 上位机路径和在该代码基线上通过的 IK/WBC 验证。上位机的权重、配置和代码应成套使用。 |
| 只有公开 `pi05_base` | 用自己的墨奇示范数据微调。使用团队已有适配分支时沿用它的数据和导出配置。自行用 openpi 时，要定义墨奇输入和输出、计算归一化统计，并使用同一配置启动服务。`pi05_droid` 的默认输出适配 Franka 的 7 轴加夹爪，适合独立验证 openpi 服务，接入墨奇需另做适配。 |

不同资料里出现了 23D、34D、64D 等不同接口。李吉祥的第 1 节记录了当时的 23D 上位机路线，第 7.17 节又给出了一个 `mobile23` 标记的板端包示例。上板以具体包清单和当前节点支持为准，导出以 checkpoint 的配置和已验证的流水线为准。上游 openpi 的 WebSocket 只是可选的外部推理接口，接入时还需要墨奇侧适配。 [墨奇真机指南第 1–2 节](https://bytedance.feishu.cn/docx/FEped9Bb3oeVktx86LmcUoyPnib#doxcnRuci2OB0XZr0c3Mcyz1TSc) · [墨奇构建分支说明](https://morphicrobot.feishu.cn/wiki/FgDAwWgV9i90mRkThfucV1M4nvg) · [全身控制推理流程](https://morphicrobot.feishu.cn/wiki/GNgawPBUXixFR8kplFycVURMnLf) · [openpi 微调](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data) · [openpi 远程推理](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md) · [DROID 动作转换](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/droid_policy.py)

## 真机第一次怎么验

1. **认机和点检。** 拿实物 SN 和两板的访问入口，核对 Orin 与 RK3588 属于同一台机。请本体同事确认运行版本、遥操、急停、相机标定、关节零位和当前运行的 URDF。项目记录有左右臂限速配置混用、右臂第六关节限位触发 IK 失败、刷写和运行 URDF 来源不同的案例。 [V1.2 上机 SOP](https://morphicrobot.feishu.cn/docx/RdHYdSvdvobuCpxQpUXciuKVnLh) · [项目问题记录](https://morphicrobot.feishu.cn/wiki/BuAuwggtLi5Q63kN0gxc7wcKnhh)
2. **先让模型出答案，控制链仍隔离。** 用 `mz2501-field-debug` 验包、备份、注册和加载，确认目标任务成功、模型版本正确。检查实际相机帧、机器人状态、里程计/坐标变换和 WBC/IK 的接收关系。再使用录制观测做隔离推理，核对动作块大小、单位、时间步、夹爪方向、末端位姿坐标系和底盘动作含义。 [真机指南五级验收](https://bytedance.feishu.cn/docx/FEped9Bb3oeVktx86LmcUoyPnib#doxcnsqia7H20Fmw0M37BbcKF7g)
3. **先复现已验证的场景。** 按模型对应的初始姿态、地图/定位和桶的位置布置。手册的移动操作路径由 Orin 侧先提供定位，再用 RK3588 上对应版本的 WBC。现场清空工作区域，有人持急停并确认取消后的停止行为，再测一次完整任务。通过的证据是瓶子被抓稳、抬离地面、按任务放下，且取消后停稳。需要排障时录一段包含任务触发、执行和取消/异常的 MCAP。 [移动操作流程](https://morphicrobot.feishu.cn/wiki/GNgawPBUXixFR8kplFycVURMnLf) · [录包与试跑](https://bytedance.feishu.cn/docx/FEped9Bb3oeVktx86LmcUoyPnib#doxcnZzFVpnjXERBC4guolwoHng)

## 手头的 MQ03 仿真能先做什么

- `planned_pick` 已验证已知瓶位、固定底盘和腰、左手持桶、右手按规划抓取的情形。它适合明确一次成功捡瓶的判据，也可帮助对照手与瓶子的接触。策略测试需增加实时相机和机器人状态输入，把模型输出逐段交给仿真控制，并测试几个留出的瓶子位置。仿真中的夹爪 `closure_fraction` 从 0（开）到 1（合），该资产配置里记录的硬件 `position` 方向相反。最终以目标真机接口定义核实。 [仿真假设](planned_pick/README.md) · [夹爪配置](assets/morphic-v1.2-native-gripper/control_profile.json)
- `ground_trash` 处理过 V1.2 的真机片段，现有脚本导出了头部和右腕图像、测量关节和底盘里程计，可先检查观测和时序。这个提取脚本未导出监督动作。要训练，应先找原始录包及完整动作列，按选定模型定义同步相机、状态、动作和指令，保留额外场景做评估。 [V1.2 片段元数据](ground_trash/source.json) · [现有提取脚本](ground_trash/prepare.py) · [官方 LeRobot 转换示例](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/convert_libero_data_to_lerobot.py)
