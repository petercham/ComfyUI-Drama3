# Tiered expert store: VRAM cache ⊂ pinned RAM hot set ⊂ SSD full backing

Design for holding Drama 3's routed experts on disk instead of pinning all of them in host RAM.
Companion decision record: [adr-001-tiered-expert-backing.md](adr-001-tiered-expert-backing.md).

Status: design (no behaviour code touched). Target branch: `feat/tiered-expert-store`.
Baseline commit read for this document: `cb44d7c`.

## 0. The problem, arithmetically

`experts="in RAM"` (the default) puts every routed expert of every layer into pinned host memory:
`ExpertStore.add` -> `QuantHostBank`/`FP8HostBank` -> `pinned()` (`offload.py:54-58` copies each bank
field into a fresh `torch.empty(..., pin_memory=True)`). For the int8 ConvRot file (36.04 GB) that
means ~36 GB of **locked** RAM at load time, on top of the transient copy of the file the loader
itself produces (`comfy.utils.load_torch_file` materialises the state dict before `add` replaces
the modules, and `CoreModelPatcher.is_dynamic()` is false, so `load_state_dict(assign=False)`
copies into additionally allocated module buffers — a second full transient footprint).

On the reference host (single RTX 4090 24 GB, 64 GB system RAM with a resident 64 GB-class
neighbour, ~20 GB available) both peaks exceed what the machine can hand out: the full pin is
arithmetically excluded before generation ever starts. The machine can still hold:

- L1: a VRAM slot cache of a few GB (what `expert_cache_gb` already sizes), and
- L2: a bounded set of experts in pinned host memory (a few to a dozen GB), and
- L3: the whole file resident on SSD, read by expert on demand.

A decode step uses 8 of each layer's 256 experts; one expert is ~3.5 MB in the int8 file
(36.04 GB / (40 layers x 256 experts)). If every expert a step reads were cold and came from the
disk, that would be ~1.1 GB per frame (~45 ms on a Gen4 NVMe, ~130 ms on SATA) — which is exactly
why L2 exists and why the acceptance measure is steady-state throughput and jitter, not a load-time
boolean.

## 1. Contract: ExpertStore tiers

### 1.1 Tiers and identities

An expert is identified by `(layer, expert)`, `layer` in [0, 40), `expert` in [0, 256), as today
(`SlotPool` keys). The store answers a read for `(layer, expert)` from the first tier that holds it:

- **L1 — VRAM slot cache.** Unchanged: `SlotPool`, sized by `expert_cache_gb` (0 = what VRAM is
  free at generation start). Its fills now source from L2, never from L3 directly.
- **L2 — pinned RAM hot set (new).** A per-layer arena of `k(layer)` expert-sized slots in pinned
  host memory, sized by the new `ram_budget_gb` input split evenly across layers (even split keeps
  each layer's worst-case step cost uniform; the routing distribution decides what lands in it).
  The decode kernels read missed experts from L2 exactly as they read them from the full banks
  today, through a per-layer index (see 1.3). L2 slots are LRU-managed by the store's host threads.
- **L3 — SSD full backing (new).** The converted `.safetensors` file itself. Every expert field of
  every layer is a contiguous byte range in the file (safetensors gives per-tensor offsets; expert
  `e` of field `F` of layer `L` is `rows(F)` rows at `offset(F) + e * rows(F) * row_bytes(F)`).
  Reads are random, per expert, by a background thread; they populate L2, never L1 directly.

"Everything pinned in RAM" (today's behaviour) remains expressible as the degenerate case
`ram_budget_gb >= total expert bytes`: every `(layer, expert)` is loaded into L2 at load time and
L2 == L3's whole image; the code path is identical.

### 1.2 New/changed ExpertStore surface

```
ExpertStore(cache_bytes, pin, ram_budget_bytes=0)
    ram_budget_bytes 0: no L2 — pure L1 over L3 (degenerate low-RAM path, must not crash).

add(experts)                       # unchanged: full in-RAM banks (the "in RAM" input)
add_disk(experts, path, fields, num_experts)
    # takes a layer's experts module without materialising it: keeps per-field
    # (file offset, rows, row_bytes, dtype) descriptors (L3) and allocates the layer's
    # L2 arena slots lazily; returns the OffloadedExperts replacement as add() does.

ensure_hot(layer, expert, sync=False)
    # schedule/read (layer, expert) into an L2 slot; sync=True only outside graph replay
    # (prefill, host-lookup decode) where a blocking disk read is acceptable.

hot_layer(layer) -> (arena_fields: {name: pinned tensor}, hot: int32 tensor[num_experts])
    # hot[expert] = arena slot, or -1 (expert is L3-only or being evicted).

between_steps()                    # unchanged name; now also: settle copy stream, apply
                                   # L2 fill/evict batch, upload the hot table once.
report()                           # now logs L1 hits, L2 hits, L3 reads/bytes/bandwidth.
```

Sink and refill rules (the descent is always one tier at a time; a read never skips a tier):

1. Read `(L, e)`: L1 table hit -> kernel reads its slot (unchanged).
2. L1 miss, L2 hit -> decode: `resolve_experts` assigns code 1 (fill) as today and the GEMV reads
   the L2 arena slot and fills the L1 slot inline. Prefill: the grouped kernel reads the arena slot.
3. L1 miss, L2 miss ("cold"): decode with the int8 CPU side available -> the expert is planned as
   code 2 (CPU) exactly as the existing late-host machinery handles it; the host reads it from L3
   (via `ensure_hot` with a synchronous stage into a small reusable pinned staging arena), runs it
   on the CPU, and *also* schedules its fill of a real L2 slot for the next steps. A cold expert is
   paid once per step per layer, not repeatedly, because the fill lands before the next replay.
   Decode without the int8 CPU side (w4/w6/fp8 files) -> the store runs the step through the
   existing **host-lookup decode** (`self.cache.slots` path, `offload.py:397-400`), which copies
   each missed expert in from the bank interface; the bank's source is L2 when hot and L3 when
   cold (a blocking read there). That path is not sync-free but is correct for every format.
4. L2 eviction: LRU by use counts the store keeps host-side (mirroring `SlotPool.score` discipline,
   half-life 128 passes). **Invariant: a slot whose hot entry is >= 0 is never rewritten during a
   decode step; every L2 content change (fill into a fresh slot, eviction) is applied in the
   step-boundary window** (`between_steps`, after the L1 promote copies have settled), followed by
   one upload of the hot table. In-step background threads only write slots that are currently
   outside the hot table (fresh slots), so graph replay can never read a half-written slot.

### 1.3 Kernel addressing (the only CUDA-side change)

The GEMV/grouped kernels today index the pinned bank contiguously:
`host_w + id * N * K` (`kernels.py`, gemv_int8/gemv_fp8/gemv_codes/grouped_int8/grouped_fp8).
With a bounded L2 the arena is not expert-indexed. Kernels gain one indirection: a per-layer
`const int* hot` device table (int32, `num_experts` entries, allocated once per store, values
updated only between steps):

```
int s = hot[id];                      // -1: not in L2
w = s >= 0 ? arena_w + s * N * K : ...
```

`resolve_experts` consults the same table before deciding plan codes: an expert in neither L1 nor
L2 becomes code 2 (CPU side on) or the step takes the host-lookup path (CPU side off), so the GEMVs
never see a code 1/2 plan with `hot < 0` during a sync-free replay. Because the table's device
address is fixed for the whole session and its *values* change only between replays, CUDA graph
capture is unaffected: each replay reads the table as of its own launch.

For prefill, the host builds `groups` rows `(expert, slot, fill, first, rows)`; cold experts are
staged `ensure_hot(sync=True)` before the launch (prefill is host-driven, not graph-captured, so a
sequential stage is legal; the int8 CPU split is unchanged and keeps covering the bulk).

### 1.4 Backward compatibility

- `experts="in RAM"` keeps today's constructor path (`ExpertStore(cache_bytes, pin)`, full banks)
  byte-for-byte; the tiered store is a new construction (`add_disk`), selected by the new input.
- `pin_experts=False` keeps its meaning: nothing is pinned, the kernels cannot read banks, decode
  uses the host-lookup path. With the tiered store this also disables L2 (an unpinned arena buys
  nothing and can hurt); `ram_budget_gb` is then ignored and the store runs pure L1 over L3
  through the host-lookup decode.
- `ram_budget_gb` at or above the file's expert bytes equals the old full-pin behaviour (1.1).
- Session lifetime, `session()` sizing of L1 from `expert_cache_gb`, `CpuSide`, `voice_guidance`
  and `lines_at_once` gating on `sync_free` — all unchanged.
- `second_gpu`/`split_layer`: orthogonal. L2/L3 are host-side and device-agnostic; L1 stays one
  `SlotPool` on the session device as today.

## 2. L3 backing: how a cold expert is read from disk

The converted file is `.safetensors`: each tensor is one contiguous, page-aligned byte range, and
each expert bank is one tensor per layer per field (`model.layers.N.mlp.experts.gate_up_proj.weight`
= `[E*2I, K]` int8, `.weight_scale` = `[E*2I]` fp32, and likewise for `down_proj`; W4A8 adds
`weight_s_rel`/`weight_s_channel`/`weight_codebook`, FP8 uses `weight`+`weight_scale_inv`). Expert
`e` of a bank field is therefore the byte range
`[start(F) + e * rows(F) * stride(F), + rows(F) * stride(F))` — a single ~3.5 MB contiguous read.
Three candidate backings:

**A. mmap the safetensors (`safetensors.safe_open(..., framework="pt")` + slice, or `mmap` module).**
Pros: zero copy through the page cache on repeat reads; simple addressing. Cons on this host:
Windows' standby/modified-page behaviour means an evicted page of a *cold* mmap region faults back
in on the next read, and with a 64 GB neighbour compressing available RAM the OS can evict much of
a 36 GB mapping between takes — the miss cost becomes uncontrolled random-fault latency, invisible
to the store's own accounting. Worse, PyTorch tensors from a mmap keep the mapping alive; releasing
requires care. `comfy.utils.load_torch_file` already has a `DISABLE_MMAP` escape hatch, signalling
the ecosystem's stance on Windows mmap.

**B. Explicit positional reads over an independent descriptor (pread via `os.pread`/overlapped IO
into a fixed pinned staging arena).** Pros: read volume is *explicit and metered* — the store counts
every byte, so bandwidth/miss telemetry is first-class (the acceptance measures need exactly this);
the staging arena is a fixed set of pinned slots (reused), so it never grows RAM under pressure and
feeds `cudaMemcpyAsync`-style H2D without touching the page cache. Reads bypass the page cache only
in the sense that the OS may still cache them — but the store never *depends* on it. Cons: manual
offset bookkeeping (one `FieldMap` parsed from the safetensors header at load, trivial); one copy
(page cache -> staging) which we pay into pinned memory anyway.

**C. Startup prefetch of a bounded prefix into L2.** Not a backing, a warming policy: orthogonal to
A/B and useful in both (read the first pass's routing profile or simply layer-major fill of the
budget). Adopt as an option over B, default on for the first generation only if cheap (a single
sequential pass over the first `ram_budget_gb` worth of the file, ~seconds on NVMe at ~3 GB/s).

**Decision: B** (metered pread into fixed pinned staging slots), with C as the default warming
policy over it. A is rejected for this host's profile; the FieldMap abstraction keeps A a possible
later swap (the store's L3 interface is `read(layer, field, expert) -> bytes into slot`).

Windows/pinned interaction notes,照登:
- Pinned memory on Windows is `VirtualLock`-backed and bounded by the process' locked-memory quota;
  today's full pin of 36 GB is at/over that quota on common setups, which is a second reason B's
  fixed arena is safer than growing pins. `ram_budget_gb` must stay well under (avail RAM − headroom);
  the loader hard check becomes `avail >= ram_budget_gb + margin` (margin covers the loader's own
  transient state-dict copy of the *non-expert* parts, ~4 GB for the int8 file: the expert tensors
  are popped before the model is built — see 3).
- The CUDA pinned staging arena must be allocated with `pin_memory=True` on the same device context
  as today's `pinned()` helper; copies into it (`tensor.copy_`) are the same pattern the existing
  loader already uses.
- Sequential pread of a 3.5 MB expert is 2-3 page faults if cached, a few hundred µs on NVMe cold;
  at 40 layers x ≤8 misses/step this fits inside the CPU-side budget the code already models
  (`PCIE_BYTES_PER_US`, `CPU_EXPERT_US`) once L2 absorbs the hot set.

## 3. Change surface (file x function)

Estimated diff ~500-700 lines total (design-phase estimate, to be re-checked on the施工 ticket).

| File | What changes | Est. |
|---|---|---|
| `drama3/offload.py` | New `DiskBackedStore(ExpertStore)` subclass (or a mode inside `ExpertStore`): `add_disk`, L2 arena alloc (`L2Arena` per layer: pinned tensors of `k` slots + device `hot` table), `ensure_hot`, staging arena + reader thread, eviction batch in `between_steps`, extended `report`. `pinned()`/`kernel_bank`/kernels wrappers unchanged. | ~250 |
| `drama3/kernels.py` | NVRTC sources: `resolve_experts` gains `const int* hot` and pre-resolves L2 misses (code 2 / host path signal); `gemv_int8`/`gemv_fp8`/`gemv_codes`/`grouped_*` replace `id * N * K` with `s = hot[id]; s >= 0 ? arena + s * ... : <unchanged slot math>` (fp8/codes fill path writes slot as today). Python launchers add the `hot`/arena arg pairs. | ~80 |
| `drama3/loader.py` | `load_drama3`: new `ram_budget_gb` param. For `experts="on disk"` the file is opened **without** `comfy.utils.load_torch_file` over the whole file (that would materialise all 36 GB and defeat the mode on a 20 GB host): a `safetensors.safe_open` pass reads the header, records the expert tensors' `(offset, rows, stride, dtype)` into a per-layer `FieldMap`, and `get_tensor`s only the non-expert keys (~4 GB on the int8 file); the model is built with the expert modules as today and `add_disk` replaces them from the FieldMap. Availability check via `ctypes` `GlobalMemoryStatusEx` (no new dependency). | ~120 |
| `nodes.py` | `experts` combo gains `"on disk"`; new `ram_budget_gb` Float input (advanced=False); tooltips; validation (budget ≥ one expert pair; ≤ avail; `in VRAM` unchanged). | ~40 |
| `drama3/model.py` | untouched (the `OffloadedExperts` stand-in is already the swap point). | 0 |
| `drama3/generate.py` | untouched except it already calls `between_steps()`/`after_layer` — the tier store reuses those hooks. If the store needs a pre-step settle, hook inside `between_steps`. | 0-10 |

Risks (登记, each needs a test on the施工 ticket):
1. **CUDA-graph pinned-address stability.** Decode graphs record the *addresses* of the bank fields
   (`host_fields` pointers passed at capture). The L2 arena tensors must be allocated once per
   session (or load), never reallocated on resize; eviction/fill only changes *contents* and the
   `hot` table values. `SlotPool` already lives per-session with fixed fields — same discipline.
   A bank that was whole-pinned today and becomes an arena changes nothing about capture, but any
   "shrink arena to save RAM mid-session" idea is forbidden; arena size is fixed at load.
2. **`hot` table read by kernels at fixed address across sessions.** Allocate it once in the store
   (like `CpuSide` buffers), copy values in at session start and in `between_steps`.
3. **CPU-side double read**: a cold expert is CPU-run from the staging copy while its L2 fill reads
   the same range again; acceptable (one extra 3.5 MB read the same step), noted for telemetry.
4. **Consistency with `repeatable_takes`**: the tier path changes *which* experts are cold, not the
   arithmetic; with `repeatable=True` the CPU side is off, so the disk path in decode runs only
   through host-lookup decode for non-int8 — deterministic per format as today.
5. **Loader transient memory**: "on disk" must never route the expert tensors through RAM — that is
   why the loader switches to `safe_open` selective reading instead of `load_torch_file` over the
   whole file (see the loader row above and ADR consequence 2). The whole-file state dict would
   spike at ~36 GB on a 20 GB host and defeat the mode at its own front door.
6. **FP8 banks on disk**: `FP8HostBank` flattens `[E, rows, cols]` into rows; offsets map the same
   way (one tensor per layer/field), and the fp8 decode path is not sync-free anyway — host-lookup
   covers it; kernels' fp8 indirect table is optional (can keep direct `id * N * K` for fp8 while
   L2 arena holds full banks in the same flattened layout — decide at施工, low stakes).

## 4. Input surface (Load Drama 3)

```
experts:  ["in RAM", "in VRAM", "on disk"]      default unchanged ("in RAM")
    "on disk": experts resident on SSD (L3), a bounded pinned RAM hot set (L2),
               and the VRAM slot cache (L1). For machines that cannot hold the
               file in RAM; needs an NVMe-class disk for good throughput.
ram_budget_gb: Float, default 8.0, min 0.0, max 256.0, step 0.5
    RAM held pinned for the expert hot set when experts are "on disk"; 0 runs
    the VRAM cache directly over the disk (works, slower). The load refuses a
    budget above free RAM minus a margin and says so.
expert_cache_gb: unchanged (L1).
pin_experts: unchanged; with "on disk" it selects whether L2 exists at all
    (off => host-lookup decode over the disk; the arena is only worth pinning).
```

Default `ram_budget_gb = 8.0`: on the reference host (avail ~20 GB) it leaves ~12 GB headroom for
ComfyUI itself, the loader transient, and the neighbour; 8 GB covers ~2,200 of 10,240 experts
(~21%), which is a meaningful hot set if the 8/256 routing is skewed, and degrades to
"fixed-cache-plus-CPU" if it is near-uniform (the design must and does survive L2=0).

Hard constraint change at load: today the effective requirement is
`avail >= file size` (full pin); with "on disk" it becomes `avail >= ram_budget_gb + margin`,
margin = non-expert model bytes x 2 (the assign-copy transient) ≈ 8 GB worst case on the int8
file's ~4 GB non-expert remainder — measured on the施工 ticket and the constant tuned there.

Interaction with `expert_cache_gb = 0` (auto): unchanged — L1 sizes to free VRAM at generation
start; L2 is fixed at load and does not chase VRAM. `second_gpu` semantics untouched (the combo's
"experts in VRAM (or split over two GPUs)" tooltip stays under `"in VRAM"`).

Host-20003 note (this deployment): the sibling ComfyUI instance keeps a ~64 GB model resident;
`"on disk"` is the intended mode there, `"in RAM"` stays arithmetically excluded, and this is a
usage choice, not a code special-case.

## 5. Acceptance hooks (QA steady-state profile)

Judgement is throughput + jitter under a concurrent neighbour, not a load-time boolean. The QA
fixture (task #111) records, per generation over a fixed multi-line script:

- **Per-step latency histogram** (frame decode ms, p50/p95/max) — pass band: p95 within 2x of the
  same machine's full-pin L1-only baseline at equal `expert_cache_gb`; max bounded (no unbounded
  disk-stall outliers). On the reference host no full-pin baseline exists (arithmetic exclusion),
  so the band is against the L1⊂L3 (`ram_budget_gb=0`) run and against published 4090 numbers
  (29-35 ms/frame with the CPU side).
- **Disk read bandwidth and volume**: store's own meter (`report()` line: L3 reads, bytes, MB/s)
  cross-checked against `Typeperf`/proc read counters; expectation: volume drops to a steady floor
  after warmup (first pass), floor consistent with miss rate x expert bytes.
- **Miss rates**: L1 hit%, L2 hit%, L3 read% per layer and aggregate — the routing-distribution
  question (skewed vs near-uniform) is *answered* by this number, not assumed.
- **Interference run**: generation while the basalt-class neighbour holds its resident weight —
  the mode must complete without OOM and with p95 inside the band; the L1-only boolean gate is
  explicitly *not* the verdict.
- **Regression**: `in RAM` workflows byte-identical to baseline for a fixed seed (behavior code for
  that path unchanged), and `repeatable_takes` determinism holds per format.

## 6. Upstream rebase convention (local customization register)

This fork carries the tiered store as a *local customization surface*; before each rebase onto
`upstream/main`, the register below lists the files whose local deltas must be re-verified against
upstream changes (pre-registered at the design phase so the施工 commit messages can tag
`[local-delta]`):

Register as landed by 施工 (TK-D3-FORK-2, branch `feat/tiered-expert-store`; counts are the
`cb44d7c..HEAD` diff stat, hunk counts per file):

- `drama3/offload.py` — +414/-28 lines, 13 hunks. New: `available_ram_bytes`, `FieldMap`,
  `DTYPE_BY_SAFETENSORS`, `LayerArena`, `DiskBank`, `DiskBackedStore`. Existing classes touched
  only by hot-table plumbing: `ExpertStore` hooks (`wanted_bytes`/`hot_table`/`sync_free_ok`/
  `lookup_banks`/`stage_for_prefill`/`begin_session`/`end_session`/`report_tiers`, `tiered` flag),
  `session`, `forward`, `decode`, `prefill_kernels`, and `quantized_gemv`/`quantized_grouped`/
  `grouped_experts` pass `hot=`. Landed deviations from this register: L2 full is a fixed cache
  (no LRU eviction mid-step — `used`/`clock` kept for a later LRU), `gemv_fp8`/`grouped_fp8`
  kernels unmodified (on disk refuses FP8 files), tiered-without-CPU-side turns `sync_free` off.
- `drama3/kernels.py` — +66/-34 lines, 12 hunks. `hot`/`tiered` (+`l2_reads`) in 5 NVRTC kernels
  (`resolve_experts`, `gemv_int8`, `gemv_codes`, `grouped_int8`, `grouped_codes`) + launcher args
  and `_dummy` (highest rebase friction: upstream edits to SOURCE land in the same regions).
- `drama3/loader.py` — +152/-2 lines, 4 hunks. `read_safetensors_header`, `expert_field_maps`,
  `load_drama3_on_disk` (selective `safe_open`, RAM hard check, fp8 refusal, `comfy_quant` skip),
  `expert_params`; `load_drama3` takes `experts_on_disk`/`ram_budget_gb`.
- `nodes.py` — +12/-5 lines, 2 hunks. `experts` combo "on disk" + `ram_budget_gb` input + tooltips.
- `drama3/model.py`, `drama3/generate.py` — zero changes as designed.
- `docs/tiered-expert-store.md`, `docs/adr-001-tiered-expert-backing.md` — this pair.

Convention: local commits stay confined to these files; anything else is an upstream-shaped change
and should be proposed upstream first. Rebase = replay the register as one squashed feature branch
per release if upstream churns `kernels.py`.
