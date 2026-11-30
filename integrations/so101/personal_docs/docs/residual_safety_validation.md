# SO-ARM101 Residual PPO 安全验证报告

验证日期：2026-10-16

## 1. 项目背景

本项目基于 SO-ARM101 六自由度机械臂，构建 ACT 模仿学习与 Residual PPO 强化学习实验链路。

主要模块包括：

- Leader-Follower 遥操作
- 双摄像头数据采集
- ACT 模仿学习
- Residual PPO
- 2054 维 PPO Observation
- Shadow Residual
- Residual Safety Gate
- Mock Robot 安全测试

## 2. ZERO-ACTIVE 安全验证

LeRobot 运行侧配置：

- PPO `ACTIVE_SCALE = 0.0`
- Lateral `LATERAL_ACTIVE_SCALE = 0.0`

动作计算链路：

```text
Candidate Residual
        ↓
RESIDUAL_LIMITS Clipping
        ↓
ACTIVE_SCALE = 0.0
        ↓
Active Residual = 0
        ↓
Final Action = ACT Action
```

验证结果：

| 测试项目 | 结果 |
|---|---|
| PPO ZERO-ACTIVE | PASS |
| Lateral ZERO-ACTIVE | PASS |
| 非法 ACT 动作拒绝 | PASS |

此前已完成 ZERO-ACTIVE 真机实验，本次完成离线安全计算复测。

## 3. 项目侧 0.01 Residual 验证

独立项目配置：

```python
ACTIVE_SCALE = 0.01
```

Residual 限幅：

```text
RESIDUAL_LIMITS = [0.5, 2.0, 1.0, 0.5, 0.3, 0.5]
```

动作计算公式：

```text
Clipped Residual = clip(Candidate, -Limits, Limits)

Active Residual = Clipped Residual × 0.01

Final Action = ACT Action + Active Residual
```

2026-10-16 离线计算结果：

```text
ACTIVE RESIDUAL:
[ 0.005 -0.02  0.01  -0.005  0.003 -0.005]

FINAL ACTION:
[ 10.005 -20.02  15.01  29.995  5.003 39.995]
```

验证结果：

- Residual Clipping：PASS
- ACT + Residual 计算：PASS
- NaN ACT 拒绝：PASS
- Inf Residual 拒绝：PASS

**注意：0.01 阶段目前仅完成离线验证，尚未完成对应真机激活实验。**

## 4. 自动化安全测试

测试文件：

`tests/test_residual_safety.py`

复现命令：

```bash
cd ~/Projects/SO101-ACT-Residual-PPO

PYTHONPATH="$PWD/src" python -m pytest -q \
tests/test_residual_safety.py
```

2026-10-16 测试结果：

```text
9 passed in 2.18s
```

测试覆盖：

- PPO ZERO-ACTIVE
- Lateral ZERO-ACTIVE
- 项目侧 0.01 Residual
- NaN、Inf、-Inf ACT 拒绝
- NaN、Inf、-Inf Residual 拒绝

## 5. 历史 Mock 安全测试

测试文件：

`scripts/test_ppo_dispatch_safety_20261010.py`

运行命令：

```bash
cd ~/Projects/SO101-ACT-Residual-PPO

PYTHONPATH="$PWD/src" python \
scripts/test_ppo_dispatch_safety_20261010.py
```

测试结果：

```text
ALL MOCK SAFETY TESTS PASSED
ACTIVE_SCALE: 0.0
REAL ROBOT CONNECTED: NO
REAL ROBOT COMMANDS SENT: NONE

EXIT CODE: 0
```

该测试通过 Mock Robot 模拟动作发送，不代表已完成真实硬件的全部安全验收。

## 6. 代码质量检查

Ruff：

```bash
ruff check src/so101_residual tests/test_residual_safety.py
```

结果：

```text
All checks passed!
```

Git diff：

```bash
git diff --check
```

检查未发现错误。

## 7. 已完成的实验

- ACT 真机抓取历史验证
- Residual PPO 离线学习验证
- ZERO-ACTIVE 真机历史验证
- ZERO-ACTIVE 离线安全验证
- 0.01 Residual 离线计算验证
- 9 项自动化安全测试
- 历史 Mock 安全测试

## 8. 尚未完成的验证

- 0.01 Residual 真机激活验证
- PPO 对真实抓取成功率提升的对照实验
- 完整动作下发链路的最终真机验收

## 9. 真机安全要求

真实机械臂实验之前，必须检查：

1. 机械臂实时关节状态。
2. 机械限位及工作空间。
3. 动作单位及 Residual 作用尺度。
4. 夹爪状态和目标物体位置。
5. 安全停机与人工接管机制。

不能仅凭离线验证结果直接提高 Residual 激活比例。

## 10. 结论

SO-ARM101 ACT + Residual PPO 项目已完成
Residual 安全计算与 Mock 回归验证。

当前具备可重复运行的自动化安全测试。

项目侧 0.01 Residual 仍属于离线验证阶段，
不能将其记录为已经完成的真机强化学习效果验证。
