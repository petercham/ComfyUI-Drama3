# ADR-001: Tiered expert backing (VRAM cache ⊂ pinned RAM hot set ⊂ SSD)

Date: 2026-12-05 (design) · Status: proposed (awaiting施工 ticket)
Deciders: architecture seat (fork channel), task TK-D3-FORK-1 · Full design: [tiered-expert-store.md](tiered-expert-store.md)

## Context

`experts="in RAM"` pins the full routed-expert set in locked host memory at load
(`offload.py:57` `torch.empty(pin_memory=True)` per bank field). On the reference host
(one RTX 4090 24 GB, 64 GB system RAM with a resident 64 GB-class neighbour, ~20 GB
available) the int8 ConvRot file's 36.04 GB full pin exceeds what the machine can hand
out: the mode is arithmetically excluded before generation starts, while the hardware
can hold a small VRAM cache and a bounded pinned RAM set, and the file itself can live
on SSD. Baseline read: `cb44d7c`.

A decode step reads 8 of each layer's 256 experts (~3.5 MB per int8 expert). Every
steady-state miss paid from SSD (~1.1 GB/frame if all cold) is too slow for the step
budget; the design therefore needs a pinned RAM tier between the VRAM cache and the
disk, with the disk tier read by expert id, and the whole thing measured by steady-state
throughput and jitter rather than a load gate.

## Decision

1. **Three tiers, one identity.** `(layer, expert)` reads descend L1 (VRAM `SlotPool`,
   unchanged, sized by `expert_cache_gb`) → L2 (new bounded pinned-RAM arena per layer,
   sized by new input `ram_budget_gb`, even split across layers, LRU) → L3 (the
   `.safetensors` file itself, read by pread into fixed pinned staging slots). A read
   never skips a tier; L1 fills source from L2 only. Full-pin is the degenerate
   `ram_budget_gb >= total` case; L2=0 (pure L1 over L3) is a supported configuration
   that must not crash.

2. **L3 backing = metered `pread` into a pinned staging arena (option B), not mmap.**
   Chosen because read volume becomes explicit and self-metered (the acceptance
   telemetry needs exactly that), the pinned arena is a fixed footprint that never
   grows under memory pressure, and Windows mmap page-cache behaviour under a 64 GB
   neighbour makes repeat-read cost uncontrolled and invisible. Startup warming (option
   C) rides on top as a default-on policy for the first pass. The L3 interface stays a
   two-method abstraction so mmap (A) remains a possible later swap.

3. **Kernel addressing gains one per-layer indirection.** The GEMV/grouped kernels
   replace `id * N * K` with a fixed-address device table `hot[expert] → arena slot`;
   `resolve_experts` consults it and routes experts in neither L1 nor L2 to the CPU
   side (int8, code 2) or forces the existing host-lookup decode (other formats).
   CUDA-graph replay is safe because arena addresses are fixed for the session and
   table *values* change only in the step-boundary window (`between_steps`); in-flight
   threads only write slots outside the hot table.

4. **Loader reads selectively on disk.** "on disk" switches to `safetensors.safe_open`:
   header gives the per-layer expert `FieldMap` (offsets/rows/strides); only non-expert
   tensors (~4 GB) are materialised. This is a hard consequence of the goal: the current
   `load_torch_file` full state dict (36 GB) would spike at the front door of the mode
   that exists to avoid that spike.

5. **Input surface.** `experts` combo gains `"on disk"` (default stays `"in RAM"`);
   new `ram_budget_gb` Float (default 8.0 — conservative for the 20 GB-avail host,
   ~2,200 experts ≈ 21% of the set); load-time check becomes
   `avail >= ram_budget_gb + margin` (margin ≈ non-expert transient, tuned on the
  施工 ticket). `expert_cache_gb`, `pin_experts`, `second_gpu`, `split_layer` keep
   their meanings; with "on disk", `pin_experts=False` collapses to host-lookup
   decode over the disk.

## Consequences

- **Enables** Drama 3 on single-24 GB-card hosts with compressed RAM (the 20003-class
  deployment running beside a resident 64 GB neighbour), and on smaller rigs generally.
- **Does not promise** full-pin throughput when routing is near-uniform over 256
  experts: the 8-of-256 routing locality is an open empirical question; the acceptance
  fixture's L2-hit-rate meter answers it (design tolerates the answer "L2 buys little"
  by degrading to L1⊕CPU-side, not by failing).
- **Cost**: ~500-700 lines across `offload.py`/`kernels.py`/`loader.py`/`nodes.py`;
  NVRTC kernel edits are the rebase-friction centre (register in design §6).
- **Risk register** rides in design §3 (graph address stability, fixed `hot` table
  allocation, cold-expert double read during CPU-run+fill, FP8 path scoping, loader
  transient). Each gets a施工-ticket test; none is accepted as unmitigated.
- **Compatibility**: no change to existing "in RAM"/"in VRAM" behaviour (their code
  paths are untouched); seed determinism claims unchanged per mode (`repeatable_takes`
  semantics preserved; the tier path changes which experts are cold, not arithmetic).

## Alternatives considered

- **Keep full pin, ask for more RAM** — rejected: the host profile (neighbour-resident)
  is the deployment, not an accident; and 36 GB pinned is at Windows locked-memory
  quota limits regardless.
- **mmap the safetensors for L3** — rejected on this host's page-cache profile (§2 option A).
- **Swap/out unpin experts into pageable RAM instead of a pinned arena** — rejected:
  pageable misses break the kernels' sync-free decode premise (they read pinned banks
  from CUDA graph replay); an unpinned arena buys no capacity that L3 reads don't already cover.
- **Per-expert separate files (re-convert the checkpoint)** — rejected: forks the file
  format from upstream convert tooling for zero benefit; safetensors ranges already give
  O(1) per-expert addressing.

## Corrections to the tasking (现场勘正)

The task brief's line anchors matched the code at `cb44d7c` (`pinned()` L54-58; the
brief said L57 — it is the `torch.empty(pin_memory=True)` line inside `pinned()`, L57;
consistent). `ExpertStore(int(expert_cache_gb * 1024**3), pin_experts)` at
`loader.py:127` confirmed. One substantive refinement over the brief: the brief assumed
"mmap/pread" as an open choice; this ADR closes it to pread (decision 2) and closes the
loader path to selective `safe_open` reading (decision 4) — the brief's "装载硬约束从
avail≥全量降为 avail≥预算" is adopted verbatim as decision 5's constraint.
