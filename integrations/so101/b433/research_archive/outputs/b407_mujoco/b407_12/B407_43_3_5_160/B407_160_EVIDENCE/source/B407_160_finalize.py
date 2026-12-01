#!/usr/bin/env python3
"""B407.160 immutable-ish evidence snapshot; NO MuJoCo stepping, no robot actions."""
import hashlib
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

if os.environ.get('ACTIVE_SCALE') != '0.0' or os.environ.get('HARDWARE_APPROVED'):
    raise SystemExit('SAFETY_FAIL: export ACTIVE_SCALE=0.0; unset HARDWARE_APPROVED')

ROOT = Path('outputs/b407_mujoco/b407_12').resolve()
PROJECT = Path.cwd()
RELEASE = ROOT / 'B407_43_3_5_157' / 'b407_157_RELEASE.json'
FINAL = ROOT / 'B407_43_3_5_159' / 'b407_159_final_simulation_report.json'
AUDIT = ROOT / 'B407_43_3_5_158' / 'b407_158_release_contact_audit.json'
for f in (RELEASE, FINAL, AUDIT):
    if not f.is_file():
        raise SystemExit(f'MISSING_REQUIRED_FILE: {f}')

def read_json(p):
    with p.open(encoding='utf-8') as f:
        return json.load(f)

def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

r, s, a = read_json(RELEASE), read_json(FINAL), read_json(AUDIT)
records = r.get('records', [])
scene_hash = r.get('scene_hash')
scene = Path(r.get('scene','')).expanduser()
checks = {
    'release_has_1099_frames': len(records) == 1099,
    'final_report_1099_frames': s.get('simulation_frames') == 1099,
    'scene_hash_consistent': bool(scene_hash and scene_hash == s.get('scene_hash')),
    'last30_stable': s.get('last30_position_stable') is True,
    'last30_pad_free': s.get('last30_no_pad_contact') is True,
    'last30_table_contact_30': s.get('last30_table_contact_frames') == 30,
    'final_object_inside_bin1_xy': s.get('final_xy_fully_inside_bin1') is True,
    'final_placement_candidate': s.get('stable_placement_candidate') is True,
    'audit_last30_pad_free': a.get('gripper_released_candidate') is True,
}
if scene.is_file():
    checks['scene_file_hash_verified'] = sha256_file(scene) == scene_hash
else:
    checks['scene_file_hash_verified'] = False

if not all(checks.values()):
    print('========== B407.160 VALIDATION FAILED ==========')
    for k,v in checks.items(): print(f'{k}: {"PASS" if v else "FAIL"}')
    raise SystemExit('FAIL: required evidence inconsistent; no seal created')

out = ROOT / 'B407_43_3_5_160'
package = out / 'B407_160_EVIDENCE'
zip_path = out / 'B407_160_EVIDENCE.zip'
# Avoid overwriting or silently changing previous seal artifacts.
if package.exists() or zip_path.exists():
    raise SystemExit(f'ALREADY_SEALED: {out}; inspect existing outputs before rerunning')
package.mkdir(parents=True, exist_ok=False)
(pack_files := package/'evidence').mkdir()
(pack_sources := package/'source').mkdir()

# Only selected essential replay evidence and milestone summaries; preserve originals.
needed = [
    (157, 'b407_157_RELEASE.json'),
    (159, 'b407_159_final_simulation_report.json'),
    (158, 'b407_158_release_contact_audit.json'),
]
optional = [
    (142, 'b407_142_MARGIN.json'),
    (149, 'b407_149_summary.json'),
    (150, 'b407_150_bin1_placement_preflight.json'),
    (152, 'b407_152_summary.json'),
    (153, 'b407_153_bin1_descent_preflight.json'),
    (155, 'b407_155_summary.json'),
    (156, 'b407_156_summary.json'),
    (157, 'b407_157_RELEASE.log'),
    (157, 'b407_157_RELEASE.py'),
    (155, 'b407_155_DESCENT.py'),
]
copied = []
missing_optional = []
for stage, fname in needed+optional:
    origin = ROOT / f'B407_43_3_5_{stage}' / fname
    if not origin.is_file():
        if (stage,fname) in needed:
            raise SystemExit(f'MISSING_REQUIRED: {origin}')
        missing_optional.append(f'B407_43_3_5_{stage}/{fname}')
        continue
    target = pack_files / f'B407_{stage}_{fname}'
    shutil.copy2(origin, target)
    copied.append((str(origin), str(target.relative_to(package))))

# Copy scene under its own hash to freeze exact simulation geometry.
scene_target = pack_sources / ('scene_' + scene_hash[:16] + scene.suffix)
shutil.copy2(scene, scene_target)
copied.append((str(scene), str(scene_target.relative_to(package))))

for script in ('B407_149_guarded_horizontal_transport.py',
               'B407_151_bin1_x_alignment_preflight.py',
               'B407_152_guarded_x_alignment.py',
               'B407_153_bin1_descent_preflight.py',
               'B407_154_guarded_bin1_descent.py',
               'B407_155_descent_contact_delta.py',
               'B407_156_guarded_release.py',
               'B407_160_finalize.py'):
    from_downloads = Path.home()/'Downloads'/script
    from_workspace = Path(__file__).resolve() if script == 'B407_160_finalize.py' else from_downloads
    if from_workspace.is_file():
        dest = pack_sources/script
        shutil.copy2(from_workspace, dest)
        copied.append((str(from_workspace), str(dest.relative_to(package))))
    else:
        missing_optional.append('~/Downloads/' + script)

# Explicitly do not treat physical target identification as proven.
clear = s.get('final_xy_clearances_mm', {})
span = s.get('last30_position_span_mm', [])
penetration = s.get('last30_max_table_pen_mm')
summary = {
    'stage': 'B407.160',
    'seal_type': 'evidence_snapshot',
    'created_at_utc': datetime.now(timezone.utc).isoformat(),
    'overall': 'SIMULATION_STABLE_PLACEMENT_CANDIDATE_PASS',
    'checks': checks,
    'physics_steps_executed_by_seal': 0,
    'real_robot_connection': False,
    'torque_enable': False,
    'active_scale': 0.0,
    'scene_sha256': scene_hash,
    'records_frames': len(records),
    'final_object_xyz_m': s['final_object_xyz'],
    'final_xy_clearances_mm': clear,
    'last30_position_span_mm': span,
    'last30_table_contact_frames': s['last30_table_contact_frames'],
    'last30_max_table_pen_mm': penetration,
    'target_bin_confirmed': False,
    'independent_physical_bin_floor_verified': False,
    'full_task_success_certified': False,
    'notes': ['The BIN1 floor visualization is collision-disabled; table provides physical support.',
              'A successful controlled sequence is not evidence of pure ACT autonomy, or PPO/VLA real-time control.',
              'Continuous path validation and exact replay require original project dependencies and input models.'],
    'missing_optional_files': missing_optional,
}
(pack_files/'B407_160_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
report = f'''# B407.160｜SO-ARM101 MuJoCo 项目成果封版

封版日期（UTC）：{summary['created_at_utc']}  
验收等级：**SIMULATION_STABLE_PLACEMENT_CANDIDATE_PASS**（完整任务正式认证：**未完成**）

## 一、实验基线与闭环结果

- 最终动力学记录：**{len(records)} 帧**，物体经历抓取、抬升、横向搬运、位置修正、下降和释放。
- 最终物体中心（m）：`{s['final_object_xyz']}`。
- 物体完整XY包围盒位于BIN1内壁以内：**{s['final_xy_fully_inside_bin1']}**。
- 最终XY包围盒内壁余量（mm）：`{json.dumps(clear, ensure_ascii=False)}`。
- 最后30帧位置变化范围（mm）：`{span}`；无指垫接触：**{s['last30_no_pad_contact']}**。
- 最后30帧由`b386_table`接触支撑：**{s['last30_table_contact_frames']}/30**。
- 末尾桌面最大接触穿透：**{penetration}mm**（略高于0.1mm比较阈值；按真实读数如实披露）。
- MuJoCo 场景SHA-256：`{scene_hash}`（本次文件校验PASS）。

## 二、关键阶段

| 阶段 | 已验证内容 | 验收状态 |
| --- | --- | --- |
| B407.142 | 动力学抓取保持及越壁抬升 | 阶段PASS（依据先前实验日志） |
| B407.149 | BIN2→BIN1方向的横向运输200帧 | 阶段PASS（依据先前实验日志） |
| B407.152 | +12mm X微调，80帧稳定夹持 | 阶段PASS（依据先前实验日志） |
| B407.155 | 240帧下降，既有非指垫接触基线修正 | 阶段PASS（依据先前实验日志） |
| B407.157 | 释放后完成1099帧 | 运行PASS |
| B407.158～159 | 稳定性、物体完整XY内边界、真实桌面接触 | 证据复核PASS |

## 三、历史故障与解决

- **横向搬运姿态受限**：`wrist_flex`靠近99.033°上限；静态固定姿态规划无法全程满足原定10°全局约束。改为逐段姿态变化路径并做完整动力学验证；此方法不代表原约束达标。
- **物体左侧轻微越界**：B407.150检测约1.1647mm；B407.151静态筛选、B407.152动态+12mm修正完成。
- **下降第640帧误停止**：非指垫接触的绝对深度属于已有夹持接触，改为监控相对于稳定基线的新增/增长量；B407.155运行至879帧。
- **释放第889帧误停止**：B407.139抬升阶段的高度回落保护被错误延续至释放阶段，B407.157限定该保护的生效帧段。
- **盒底接触判断不一致**：`b386_visual_bin1_floor`不参与碰撞；释放后的真实支撑为`b386_table`。

## 四、未认证事项（必须保留）

1. **目标盒身份未确认**：BIN1究竟是否与任务定义的右盒一致，尚无独立目标身份认证。
2. **物理盒底限制**：BIN1盒底为视觉几何；稳定支撑来自公共桌面，不能宣传成真实独立盒底上的接触验证。
3. **模型贡献边界**：执行链路含ACT基线和人为设计/验证的搬运、IK、下降、释放逻辑；不代表ACT单独端到端实现，也不能据此声称Residual PPO或VLA完成闭环控制。
4. **实验范围**：一个完整仿真轨迹，不是多次随机重复统计；未证明鲁棒性成功率或真机可直接部署。

## 五、复现与数据说明

- `evidence/`保留原始记录、各阶段汇总及B407.160汇总。
- `source/`保留场景源文件（哈希固定）及实际能够收集到的阶段脚本。若有脚本缺失，请参考`B407_160_summary.json`的`missing_optional_files`清单。
- 运行环境：Ubuntu / conda `lerobot061` / MuJoCo。建议固化环境依赖、ACT权重及原始LeRobot代码版本以完成跨机器可复现；此封版不擅自拷贝大模型文件。
- 本封版脚本**只读取、校验、复制、打包**，不执行物理步进，不连接真实机械臂。

## 六、简历可用表述

基于SO-ARM101和MuJoCo搭建抓取-抬升-横向运输-盒内下降-释放的仿真操作验证流程，结合ACT模仿学习基线、IK及分阶段接触约束控制，完成**1099帧**操作记录；通过关节限位分析、动态碰撞与滑移保护、盒内完整包围盒判定和释放后30帧稳定性检查，验证物体脱离夹爪并在目标候选区域稳定落置。明确区分工程验证与VLA/Residual PPO尚未上线的能力边界。
'''
(package/'B407_160_FINAL_REPORT.md').write_text(report, encoding='utf-8')

manifest_files = []
for f in sorted(package.rglob('*')):
    if f.is_file() and f.name != 'SHA256SUMS.txt':
        manifest_files.append((sha256_file(f), f.relative_to(package).as_posix()))
(package/'SHA256SUMS.txt').write_text(''.join(f'{digest}  {name}\n' for digest,name in manifest_files), encoding='utf-8')

with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in sorted(package.rglob('*')):
        if f.is_file(): z.write(f, arcname=package.name+'/'+f.relative_to(package).as_posix())

print('========== B407.160 FINAL ==========')
print('SCENE_HASH: PASS')
print('SEAL_CHECKS:',f'{sum(checks.values())}/{len(checks)} PASS')
print('SIMULATION_FRAMES:',len(records))
print('FINAL_XY_INSIDE_BIN1:',s['final_xy_fully_inside_bin1'])
print('LAST30_STABLE:',s['last30_position_stable'])
print('LAST30_NO_PAD:',s['last30_no_pad_contact'])
print('LAST30_TABLE_SUPPORT:',s['last30_table_contact_frames'])
print('PHYSICS_STEP: FALSE')
print('TARGET_BIN_CONFIRMED: NO')
print('FULL_TASK_SUCCESS_CERTIFIED: NO')
print('OPTIONAL_FILES_MISSING:',len(missing_optional))
print('REPORT:',package/'B407_160_FINAL_REPORT.md')
print('ARCHIVE:',zip_path)
print('ARCHIVE_SHA256:',sha256_file(zip_path))
print('B407.160 COMPLETE')
