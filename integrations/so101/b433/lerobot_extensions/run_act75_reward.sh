#!/usr/bin/env bash
set -e

cd /home/pc-workzl/Downloads/lerobot061-src

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR=/home/pc-workzl/Downloads/lerobot061-src/outputs/rl_rollouts

mkdir -p "$LOG_DIR"

echo "===== ACT75 ROLLOUT START ====="

lerobot-rollout \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.id=my_so101_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }" \
  --robot.disable_torque_on_disconnect=false \
  --strategy.type=base \
  --policy.path=/home/pc-workzl/Downloads/lerobot061-src/outputs/baselines/act75_stable \
  --fps=30 \
  --duration=12 \
  --display_data=false

echo "===== REWARD CHECK ====="

OUT=$(python reward_detector.py)

echo "$OUT"

REWARD=$(printf "%s\n" "$OUT" | awk '/^reward:/ {print $2}')
RESULT=$(printf "%s\n" "$OUT" | awk -F': ' '/^RESULT:/ {print $2}')

echo "$TS,$REWARD,$RESULT" >> "$LOG_DIR/rewards.csv"

echo "===== SAVED ====="
echo "reward=$REWARD result=$RESULT"
