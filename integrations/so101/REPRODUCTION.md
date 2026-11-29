# SO101 research reproduction

## Scope

This integration extends the existing upstream SO101 modules.

- ACT imitation-learning research
- Residual PPO
- MuJoCo motion planning
- SmolVLA and PI-series research
- ROS 2 integration
- Offline safety validation

## Verified results

617 selected offline tests passed before the final
documentation and research-path changes.

Historical simulation and VLA experiments require
their original datasets, checkpoints and frozen evidence.

Independent reproduction is not yet certified.

## External configuration

Set the following environment variables to approved
local asset paths:

- SO101_PI05_MODEL
- SO101_PALIGEMMA_MODEL
- SO101_MUJOCO_MODEL
- SO101_INITIAL_ARCHIVE

The MuJoCo binary model is intentionally excluded from
ordinary Git storage. See EXTERNAL_ASSETS.json for
the expected SHA256 and repository-relative location.

A public asset download location is not yet available.

Some historical scripts also require the original
experiment workspace and pinned dependencies.

## LeRobot

Use the pinned base commit recorded in lerobot/patches.
Review the patch and licenses before applying it.

## Safety

ACTIVE_SCALE=0.0.

No hardware connection, torque enable or robot action
is authorized by this integration.

Do not execute historical research scripts in bulk.

## Attribution

The original SO101 project is maintained by vantek988.

This integration builds on the existing upstream
PR #9 and subsequent SO101 research.

Original project and LeRobot licenses are preserved.
Publication rights and license compatibility must
be confirmed before public distribution.
