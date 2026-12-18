# SO-ARM101 B440 stage results

This contribution brings the verified, curated SO-ARM101 project delivery into
PI-X-worldmodel-rl for maintainer review. It follows the merged PR #10 and adds a
separate stage archive; it does not replace existing B432 controllers or modify
active execution paths.

## Highlights

- 75 real trajectories and 26,923 frames; ACT real-robot baseline.
- B424/B425: 68/72 geometric planning, 59/72 dynamic placement from frozen
  held-object state, and 59/59 successful-case replay.
- SmolVLA demonstration-action comparison and short-horizon assisted feedback.
- π0.5 LoRA/action head adaptation: 500 updates, 25 real-observation offline
  comparisons, mean action error down 45.77%; not an unseen-task success rate.
- B437: 1,956-step historical continuous physics replay with shadow decisions.
- B438/B439: independent scenes, collision/assembly diagnostics; strict
  new-scene dynamic acceptance remains unpassed.
- B440: 730/730 selected isolated software tests and 604/604 historical
  evidence hash checks; no new training, inference, physics stepping or hardware
  access during B440 acceptance.

## Included material

The source snapshots, implementation report, figures and outcome summaries
come from the two previously reviewed B441 release commits. See
`MANIFEST.json` for exact SHA-256, source commit and target path. Exact blobs
already in upstream or this contribution are referenced instead of duplicated.

These files are a research and stage-delivery record. This PR does not certify
runtime integration against current PI-X dev or activate robot hardware.
ACTIVE_SCALE=0.0 remains the established safety condition.

B433 private maintainer-review archives, unvalidated LeRobot draft changes,
raw dataset/model weights and unpublished intermediate experiments are excluded.
