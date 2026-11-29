# SO-ARM101 项目复现说明

## 1. 环境

- Ubuntu 22.04
- Python
- PyTorch
- Hugging Face LeRobot

## 2. 本地项目目录

~/Downloads/lerobot061-src

## 3. Conda 环境

conda activate lerobot061

## 4. 硬件连接

历史端口：

- Leader: /dev/ttyACM0
- Follower: /dev/ttyACM1
- Front: /dev/video2
- Wrist: /dev/video0

运行前需要重新确认实际设备端口。

## 5. 数据集

历史记录：

local/so101_pick_place_left_to_right_final70

- Episodes: 70
- Frames: 25128

正式复现前应核实文件完整性。

## 6. ACT 模型

- outputs/act_so101_left_to_right_70_20k/
- outputs/act_so101_left_to_right_75_20k/

## 7. PPO 模型

- outputs/residual_ppo_obs2054_safe_init_20261009.zip
- outputs/residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip

## 8. 实验结果

参见 experiments.md。

## 9. 安全注意事项

真机运行前必须核对实时关节状态、
机械限位、运动空间、目标位置及力矩状态。

不得直接复用历史目标位置启动机器人。

## 10. 复现限制

本文档目前记录本机已确认的实验资产。

公开发布前需补充经过验证的安装、
训练、评估命令和完整依赖版本。
