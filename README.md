# Unitree Go2 对角小跑控制实验

这是一个在 MuJoCo 中控制 Unitree Go2 四足机器人行走的小项目。模型和网格来自
宇树公开仓库 `unitreerobotics/unitree_mujoco`。控制器在本项目中实现，不使用
预训练行走策略，也不冒充强化学习或真机结果。

![Unitree Go2 closed-loop trot demo](results/go2_trot_demo.gif)

## 做了什么

- 读取官方 Go2 模型，使用其中的 12 个腿部关节和力矩电机；
- 实现站立、起步、小跑、落地四个状态；
- 用对角腿相位差生成小跑步态：左前和右后同相，右前和左后相差半个周期；
- 用两连杆逆运动学把足端前后移动和抬脚高度转换为大腿、小腿目标角；
- 用关节 PD 计算电机力矩，并限制到官方模型的力矩范围；
- 根据机身实际前进速度在线调整步幅偏置，补偿打滑和开环步幅偏小；
- 记录每一步的基座位姿、关节角、目标角、力矩、速度和状态；
- 对比开环步幅与速度反馈在 0.2、0.3、0.4 m/s 命令下的效果。

## 运行

```powershell
conda activate arm_sim
cd "C:\Users\24964\Documents\ChatGPT\git项目\go2_trot_lab"
python experiments.py
python record_demo.py
python -m unittest discover -s tests -v
```

只运行一组：

```powershell
python run.py --speed 0.3
python run.py --speed 0.3 --open-loop
```

结果会写入 `results/`：

- `summary.csv`：六组实验的成功、均速、误差、位移、倾角、偏航等指标；
- `telemetry_*.npz`：逐仿真步原始记录，可用于后续分析或回放；
- `trot_results.png`：速度跟踪曲线与三条行走路径。
- `go2_trot_demo.mp4`：0.3 m/s 闭环小跑的 8 秒演示视频；
- `go2_trot_demo.gif`：同一段演示的轻量 GIF，可直接放进 README。

## 控制流程

```text
站立 q_home
  ↓ start(velocity)
0.5 s 平滑起步
  ↓
对角小跑步态
  ↓ stop()
0.5 s 平滑回到站立
```

步态周期默认 `0.4 s`，支撑相和摆动相各占一半。支撑腿的足端相对髋关节从前方
扫向后方，摆动腿从后向前摆并抬高。再由 PD 控制器跟踪逆解得到的关节角。

开环模式的步幅为：

```text
stride = v_cmd * duty * period
```

实测机器人会因足端接触、打滑和机身俯仰而跑得偏慢，所以闭环模式增加了一个积分
步幅修正项：

```text
bias[k+1] = clip(bias[k] + Ki * (v_cmd - v_x_body) * dt, -0.08, 0.08)
stride = v_cmd * duty * period + bias
```

## 结果怎么看

运行后重点看 `results/summary.csv` 的：

- `completed`：是否没有摔倒，并最终稳定停下；
- `mean_speed_mps`：小跑稳定阶段的平均前进速度；
- `speed_mae_mps`：实际速度与命令速度的平均绝对误差；
- `travel_x_m`：整个实验向前移动的距离；
- `max_tilt_deg`：上身最大俯仰或横滚角；
- `max_yaw_deg`：最大偏航角；
- `final_stride_bias_m`：闭环最后学到的步幅补偿量。

完整实验数值和调参过程见 `EXPERIMENTS.md`。

## 项目边界

- 模型来自宇树公开仓库，控制器、实验脚本和报告是本项目新增内容；
- 只测试平地匀速前进，没有侧移、转向、坡道和外部推撞；
- 没有使用强化学习、模仿学习或预训练策略；
- 没有传感器噪声、通信延迟和真实机器人安全验证；
- 结果只适用于这个官方模型和仿真参数，不能作为真机性能承诺。

## 文件

```text
trot_controller.py   步态、逆运动学、状态机与 PD 输出
run.py               单次仿真与指标计算
experiments.py       六组对比实验和绘图
record_demo.py       离屏渲染并导出 MP4/GIF 演示
tests/test_trot.py   三个基本测试
assets/go2/          宇树官方模型、网格及 BSD-3-Clause 许可证
results/             运行后生成的结果
```
