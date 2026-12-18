# SO-ARM101 B433 curated research snapshots

Follow-up to merged PR #10 and B440 PR #11. This directory contains only
selected B433 research source snapshots from the user's earlier delivery.
Exact already-present blobs (including PR #11) and repeated selected blobs
are omitted. Original file bytes and headers are preserved; an existing
portability candidate may be selected only when the original sole blocker
was a local path and the candidate passed the same static checks.

## Review scope

Python AST and bytecode compilation were checked without importing or
executing the modules. A conservative allowlist and pattern screen exclude
private review metadata, known credentials, absolute local paths, common
hardware-control indicators and process/dynamic-execution indicators.
These checks are not a proof of safety, independent reproducibility, or
successful integration on current dev. No model inference, training,
simulation stepping or robot hardware is accessed by the release tool.

These files are namespaced historical research snapshots for maintainer
review. They do not replace upstream runtime controllers or alter existing
execution paths. Retained license material and file headers are kept intact;
this contribution does not relicense third-party work.

The full private B433 package and held candidates remain with the project
author for separate maintainer review. No automatic merge is requested.
