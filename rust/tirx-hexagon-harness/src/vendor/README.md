# Vendored from mlc-ai/tirx-harness

These files are copied from [mlc-ai/tirx-harness](https://github.com/mlc-ai/tirx-harness)
at commit `fd65ed2999ee903dd328def5005a9a59cc95c9e4`, under the Apache License, Version 2.0
(the same license as this repository; see `LICENSE` at the root). Only a header naming the
source was added to each file.

| File | Upstream path (under `tools/src/tirx_harness/numsim/engine-rs/src/native_analysis/`) | Use here |
|---|---|---|
| `sync_partial_order.rs` | `synccheck/sync_partial_order.rs` | Synccheck's exploration of every interleaving of a synchronization skeleton, with sleep-set partial-order reduction (`SyncTransitionSystem`); stage 4 implements it for threads, barriers, DMA queues, HMX and scatter release |
| `transactional_interval_map.rs` | `racecheck/transactional_interval_map.rs` | A byte-interval map with transactions, for the shadow memory of the race check (stage 2) |

To update, copy the upstream files again and keep the header.
