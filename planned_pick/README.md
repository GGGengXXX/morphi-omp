# 墨奇 MQ03 捡瓶子

这个例子从地面上的瓶子位置出发，为右臂生成新的关节轨迹。默认抓取点在重建场景坐标系的 `(0.54, -0.31)` 米处。使用同一段实拍重建的房间、固定底盘姿态和左手持桶姿态。第二个瓶子保留在原地作为参照。

`plan.py` 从整机 USD 读取七个右臂关节的轴、锚点和限位。先求解接近、下探、抬起、投放等姿态的逆运动学，再在两组关节角之间采样一个避开桶沿的中间姿态。采样时用包住瓶身的一串球和包住桶体的圆柱估算间隙。夹爪开合由动作阶段控制。

`execute.py` 在 Isaac Sim 5.1 中以 480 Hz 执行。手腕按规划轨迹运动，原装右夹爪通过丝杆驱动，被动连杆和瓶子由 PhysX 求解。瓶子在开始前先在地面稳定，然后移到指定平面位置。开始记录后，脚本只控制手腕和丝杆。瓶子使用 30 克刚体模型，瓶子和桶的位置已知。整臂采用运动学，左手和桶的位置固定。

## 查看结果

- `planned-pick.mp4` 是 20 fps 的全景和近景双视角录像。
- `planned-pick.usda` 是可拖动时间轴的回放。保留相邻的 `../ground_trash` 和 `../assets` 目录，以便解析场景与模型。
- `validation.json` 给出夹持接触、抬升高度、张爪对照、最终静止状态，以及全过程瓶子与桶的网格相交检查。

## 在原 L20 环境复现

从本目录运行，下列命令会更新本目录中的同名结果文件。换位置时修改第一行的 `--xy`，单位为米。`--yaw` 设置横放瓶子的朝向，单位为度。超出右臂可达范围或找不到满足桶沿间隙的路径时，规划器会报错。

```sh
bash run_remote.sh plan.py --xy 0.54 -0.31 --yaw 0
bash run_remote.sh isaac execute.py
bash run_remote.sh isaac execute.py --open-only
bash run_remote.sh bake.py
bash run_remote.sh validate.py
bash run_remote.sh isaac render.py
```
