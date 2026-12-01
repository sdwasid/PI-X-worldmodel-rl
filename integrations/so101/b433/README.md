# SO101 Research Source Completion - B433

## Project administration

Planned upstream maintainer: sdwasid.

The upstream maintainer is expected to review,
prepare the final integration commit and create
the formal pull request using their own account.

Original research authorship, copyright notices
and license obligations must be preserved.

## Scope

- ACT research and data preparation
- Residual PPO research
- MuJoCo research and motion planning
- VLA and language-conditioned policies
- ROS 2 integration
- Offline hardware safety research
- LeRobot personal extensions and patches

## Validation

B432 previously passed 617 selected offline tests.

B433 includes additional historical research source.
Static syntax checks do not certify runtime behavior.

The LeRobot patch was checked against its pinned
base commit without applying it to the original repo.

## Limitations

Historical scripts may require the original research
workspace, datasets, checkpoints and frozen assets.

Independent end-to-end reproduction is not certified.

External asset inventory and publication rights
require separate review.

## Safety

ACTIVE_SCALE=0.0.

Do not execute historical scripts in bulk.
No hardware connection, torque enable or robot
action is authorized.

## Publication

This directory is a local review candidate.
It must not be published without source ownership,
license, privacy and dependency review.
