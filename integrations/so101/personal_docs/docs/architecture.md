# SO-ARM101 系统技术架构

## 1. 项目目标

基于 SO-ARM101 机械臂，实现真实数据采集、
ACT 模仿学习、真机抓取及 Residual PPO 控制研究。

## 2. 硬件平台

- SO-ARM101 Leader 主臂
- SO-ARM101 Follower 从臂
- Front 摄像头
- Wrist 摄像头
- Ubuntu 22.04

## 3. 数据采集

Leader 遥操作
→ Follower 执行动作
→ 双摄像头与关节状态采集
→ LeRobot 数据集

## 4. ACT 模仿学习

视觉图像 + 机器人状态
→ ACT Policy
→ Action Chunk
→ Follower 执行

## 5. Residual PPO

ACT 基础动作
→ PPO 候选残差
→ 残差缩放
→ 安全限制
→ 候选机器人动作

该流程为设计概述，具体实现以源码为准。

## 6. Shadow 模式

Shadow 模式用于比较基础动作与候选残差。

已完成零残差安全链路验证。

## 7. 安全控制

- 关节限位检查
- 动作幅度约束
- 温度与力矩状态检查
- 运动前安全检查
- 离线恢复逻辑测试

## 8. 实验状态

已完成 ACT 真机抓取和 PPO 离线更新实验。

PPO 是否提升真机成功率尚未证明。
