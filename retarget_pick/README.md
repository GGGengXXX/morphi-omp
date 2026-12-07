# 墨奇 MQ03 捡瓶位置泛化小样

用同一段真机示范驱动底盘、腰和左手持桶。新瓶位已知，右臂求解器优先贴近同一阶段的真机腕姿和肘角。瓶子横放，各回合朝向一致。底盘在接近时分担部分水平位移。右腕按运动学轨迹运动，原装夹爪的丝杆、被动连杆、瓶子、地面和随左手移动的桶在 Isaac Sim 5.1 的 PhysX 中交互。臂与机身的几何碰撞在回放上另行检查。

最初四个瓶位用于开发。第一轮四条都能抓起，一条通过全部初筛。调整了桶口上方松手的高度、腕角和碰撞壳的数值余量。最后一套参数应用于四个开发瓶位和一个此前未用的瓶位。五个回合各一次。front 在结束前半秒仍有明显移动，未收录。前两轮的记录在 initial_trials、second_trials。

## 视频和动作

comparison.mp4 以相同动作阶段对齐真机头部视频、上一版和这次的外部相机视频。两段仿真对应同一个平移 26 厘米的瓶位。真机列来自原瓶位。为对齐动作，各列播放时序有所调整。

候选数据在 episodes.zip 中，每个通过的瓶位包含 head.mp4、trajectory.npz 和 result.json。头部 RGB 为 540×540、20 Hz、261 帧。第 i 帧对应 NPZ 逐帧数组的第 i 行。

- time_s 为秒，source_frame 是对应真机源录像的帧位置，允许小数。
- joint_names 是列顺序。joint_target 是当前关节配置与夹爪指令，next_joint_target 是下一帧目标。旋转关节用弧度，Waist1 直线轴用米，夹爪列 1 为张开、0 为闭合。最后一帧的下一步目标重复最后一帧。
- base_xy_yaw、next_base_xy_yaw 是重建世界坐标中的底盘位姿，单位为米、米、弧度。控制量描述理想运动学跟踪。
- bottle_pose_xyzw 是瓶盖坐标原点的位置 XYZ 与四元数 XYZW，bin_xyz 是桶口中心，pad_contact_N 为两侧夹垫与瓶子的接触力模长，由 480 Hz 记录按 RGB 时间戳取样。
- camera_world_from_usd 是 USD 相机到世界的 4×4 变换（局部 -Z 向前、+Y 向上），head_rgb_K 是渲染相机的 3×3 内参。

## 通过条件

固定条件包含 7 秒时抬升超过 15 厘米、搬运段双侧接触比例超过 90%、夹持期间右肘相对同期示范最大偏差小于 25°，以及最后半秒瓶子最大线速度小于 2 厘米/秒。逐个检查 480 Hz 的 6,241 个瓶姿，要求瓶子与桶壁、桶底、提手无网格相交，最终瓶身完全在桶内。另以 20 Hz 检查右前臂和夹爪与对侧手臂、机身、地面和桶的可见网格，以及瓶子与机身和左臂。训练增益仍需真机验证。

## 复现

从 omp/planned_pick 运行下列命令。Isaac 运行用户需要能写回合目录。

    D="$(cd ../retarget_pick && pwd)"
    bash run_remote.sh "$D/make_plans.py" --cases holdout
    bash run_remote.sh isaac execute.py --case-dir "$D/holdout"
    bash run_remote.sh bake.py --case-dir "$D/holdout"
    bash run_remote.sh "$D/check_clearance.py" "$D/holdout"
    bash run_remote.sh "$D/check_trial.py" "$D/holdout"
    bash run_remote.sh isaac ../retarget_pick/render_cases.py --cases holdout

holdout/control.json 是同一条手腕轨迹、夹爪全程张开的独立对照结果。
