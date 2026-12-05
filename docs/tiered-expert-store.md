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
