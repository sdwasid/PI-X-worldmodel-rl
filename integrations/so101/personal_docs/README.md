# SO-ARM101 Embodied Intelligence

SO-ARM101 具身智能机器人操作系统

ACT · Residual PPO · MuJoCo · SmolVLA · π0.5 · ROS 2

本项目参考 π 系列技术路线，围绕真实机器人数据采集、
模仿学习、仿真强化学习、视觉语言策略适配及安全控制，
构建具身智能研究原型。

## 核心成果

| 模块 | 实验成果 |
|---|---|
| 真机模仿学习 | 75条示教轨迹、26,923帧，完成ACT真机部署 |
| 仿真强化学习 | 双场景三亮度评测6/6通过，奖励优于零残差基线 |
| VLA联合控制 | MuJoCo联合抓取抬升4/4通过 |
| π0.5 | RTX3060 12GB离线推理，探索性特征评测MAE降低8.40% |
| ROS 2 | 离线通信与安全接口综合验收11/11 |
| 安全工程 | 统一离线安全契约15/15 |

## 技术边界

联合仿真策略仍依赖成功参考轨迹。
语言目标放置、π0.5自主执行及联合策略真机部署尚未完成。
离线安全测试不代表真实机器人安全认证。

## 开源贡献

- Hugging Face LeRobot PR #5083
- Hugging Face LeRobot PR #5088

## 演示视频

🎬 **[观看 SO-ARM101 完整项目演示（中文解说，约 6 分钟）](https://github.com/vantek988/SO101-ACT-Residual-PPO/releases/tag/demo-20261020)**
- 演示视频：[90 秒求职演示（GitHub Release）](https://github.com/vantek988/SO101-ACT-Residual-PPO/releases/download/demo-20261020/SO101_Job_Demo_90s_V4_FINAL.mp4)


## 系统总体架构

![SO-ARM101系统架构](docs/project_report/SO-ARM101_项目实施报告_图文完整版/images/01_architecture.png)

## 完整项目实施报告

[阅读图文版项目实施报告](docs/project_report/SO-ARM101_项目实施报告_图文完整版/项目实施报告.md)

报告包含真机数据采集、ACT模仿学习、MuJoCo物理仿真、
Residual PPO在线仿真训练、SmolVLA、π0.5适配、
ROS 2及机器人安全工程。

## 实验成果说明

- ACT：完成真实机械臂训练与部署。
- Residual PPO：完成基于成功参考轨迹的仿真在线训练。
- SmolVLA：完成多策略联合仿真抓取抬升验证。
- π0.5：完成离线模型推理及探索性特征评测。
- ROS 2：完成离线通信与安全接口综合验收。
- 安全工程：完成统一候选动作接口离线测试。

联合控制策略尚未完成真机部署。
π0.5离线预测误差改善不等同于实际任务成功率提升。

## 开源贡献链接

- [LeRobot PR #5083](https://github.com/huggingface/lerobot/pull/5083)
- [LeRobot PR #5088](https://github.com/huggingface/lerobot/pull/5088)

## 实验索引

[核心实验与源码索引](docs/EXPERIMENT_INDEX.md)

历史实验源码和权重依赖原始开发环境，
暂不作为开箱即用的独立运行版本发布。
