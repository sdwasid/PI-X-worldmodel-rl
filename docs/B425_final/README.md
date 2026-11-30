# SO-ARM101 Embodied Manipulation

LeRobot · ACT · Residual PPO · SmolVLA · MuJoCo · ROS 2

面向桌面机器人操作的分模块研究系统，参考π系列技术思想，不宣称完整复现。

![系统架构](figures/B424/09_system.png)

| 模块 | 实验结果 |
|---|---|
| 真机示教 | 75条 / 26,923帧 |
| B424 几何规划 | 68/72 |
| B424 冻结持物动态放置 | 59/72，81.94% |
| 成功案例独立重放 | 59/59，31种轨迹哈希 |
| B425 SmolVLA | 1000步微调，30次离线推理，平均209.30 ms |
| B425 持物辅助视觉反馈 | 6/6，72动作，960物理步 |
| Residual PPO | 2054维观测，6维残差，零激活离线验证 |
| ROS 2 | JointState离线11/11（历史记录） |

![B424](figures/B424/02_progress.png)
![B425](figures/B425/10_architecture.png)

## 方法
真实示教→ACT；独立VLA研究使用图像、语言、状态→Flow Matching→动作映射→等比例限幅及持物保护→MuJoCo视觉反馈。B424规划控制是独立子系统，并非VLA端到端成功率。

## 复核与局限
`FINAL_REPORT.md` 为完整报告，`B424_cases.csv` 为72例明细，`B424_metrics.json` / `B425_metrics.json` 为统计证据。公开版仅包含报告、汇总指标、案例表及派生图表；完整校验程序及原始证据保留在私人交付包。源码脚本及原始证据建议私人归档；运行依赖原本机环境和资产。13个B424案例仍失败；VLA未完成实际抬升越墙及自主放置；π0.5未推理；PPO未验证在线增益。历史死机期间冻结完整性不可追溯。


[完整技术报告](FINAL_REPORT.md) · [72例明细](B424_cases.csv) · [B424指标](B424_metrics.json) · [B425指标](B425_metrics.json)
