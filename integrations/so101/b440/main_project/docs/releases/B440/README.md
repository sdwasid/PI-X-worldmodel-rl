# SO-ARM101 — B440 stage delivery (2026-12-18)

Independent research project on robot manipulation: LeRobot, ACT, MuJoCo,
Residual PPO, SmolVLA, π0.5 and ROS 2.

## Verified results and scope

| Work | Recorded result |
| --- | --- |
| Real robot demonstrations | 75 trajectories, 26,923 frames, 30 FPS |
| ACT real-robot experiments | Historical 20/20 success records in tested conditions; not independent all-direction generalization |
| Residual PPO | 8,192 simulation training steps; local evaluation 1/10 to 6/10; no online real-robot training |
| B424/B425 geometry and dynamic placement | 68/72 geometry; 25/72 to 59/72 dynamic placement from frozen held-object state; 59/59 successful-case replay, 53,898 steps, recorded replay state error 0 |
| SmolVLA | Historical demonstration MAE decreased 78.94%; 30 offline real-image inferences; 6/6 assisted short-horizon feedback trials; no autonomous end-to-end claim |
| B432 integration | 617/617 historical regression; integration PR submitted, merge not confirmed |
| B434 | Four position perturbations: grasp 4/4, lift 3/4, full geometry-assisted operation 3/4 |
| B436 π0.5 | RTX 3060 12GB; 813/813 weights; LoRA/action head 500 updates, 2.79M trainable parameters; real observations 25 groups: mean MAE 21.32356 to 11.56350 (-45.77%), not unseen-task generalization |
| B436 rolling inference | 300 evaluations, 50 to 5 step horizon: MAE 11.15965 to 5.38077; single-state safe execution 32 to 60 frames, not task success |
| B437 | 1,956-step continuous historical physics replay; π0.5/PPO shadow decisions did not replace the historical controller |
| B438 | 30-scene design; one batch 12/12 compiled/static checked; short local lift trials 15/36; 1,391/1,404 strict path samples failed |
| B439 | Independent mesh/assembly diagnostics and unchanged original physics regression; no approved substitute collision geometry |
| B440 | 604/604 historical evidence hashes, 78/78 B425 delivery members, 222/222 source files and 7/7 key contract checks; 730/730 selected isolated software tests actually executed (594 main + 136 LeRobot) |
| ROS 2 | Historical 11/11 offline checks |

## Limits and safety

B440 is a stage delivery, not π0.7 reproduction or strict new-scene dynamic acceptance.
No new training, inference, physics stepping or hardware access was performed in
B440. Hardware authorization remains disabled and ACTIVE_SCALE=0.0.
Do not use these results as a real-robot safety certification.

## Release scope

This review branch contains a curated outcome summary and selected audited
material, not all historical experiment code. Private B433 delivery archives
and PI-X-worldmodel-rl maintainer workflow are kept separate. Raw evidence ZIPs,
machine-specific logs, checkpoints, credentials, duplicate files, unfinished
experiments, and unrelated LeRobot changes are excluded. Original successful
artifacts and staged changes remain untouched.

The B436 adapter snapshots are experimental source with syntax checks only;
they are not active control or production safety certification.
