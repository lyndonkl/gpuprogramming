---
version: 1
default_language: triton
total_modules: 16
phases: 4
---

# Curriculum Map

The curriculum is built around one mindset shift:

> CPU thinking: *"How do I compute this?"*
> GPU thinking: *"How do I schedule data movement through the GPU efficiently?"*

Every module reinforces that shift. Modules are sequenced so each new concept attaches to an already-internalized one. Skipping ahead is allowed but the orchestrator must record the gap in `learner-state.json` so it can be revisited.

## Module fields

Each module entry below carries:

- **slug** — kebab-case identifier (used in journal paths and learner-state)
- **phase** — 1 (fundamentals) / 2 (toolkit) / 3 (DL kernels) / 4 (advanced)
- **prereqs** — slugs of modules that must be mastered first
- **mental_model_target** — the one-sentence picture the learner should leave with
- **anti_patterns** — 2-4 "what it is NOT" framings the misconception-curator must hit
- **kernel_challenge** — the artifact the learner is expected to produce by the end
- **mastery_signals** — the observable things that mean "this is internalized"

---

## Phase 1 — GPU fundamentals

### M01. The execution model (threads, warps, programs, grids)

- **phase:** 1
- **prereqs:** none
- **mental_model_target:** A GPU is a herd of thousands of cheap workers that run in lockstep groups of 32; your job is to give the herd work that fits that shape.
- **anti_patterns:**
  - A GPU is "a faster CPU with more cores" — wrong; the cores are weak individually and only fast when coordinated
  - Each thread is independent — wrong; threads in a warp execute the same instruction or wait
  - "More threads = more parallelism" — wrong above the occupancy sweet spot
- **kernel_challenge:** Predict, then measure, what happens when you launch a Triton vector-add with block sizes 32, 128, 1024, 4096. Explain the U-curve.
- **mastery_signals:** Can explain warp divergence to a non-GPU programmer; can size a block without guessing.

### M02. The memory hierarchy

- **phase:** 1
- **prereqs:** M01
- **mental_model_target:** Registers and shared memory are on-chip and free; HBM is off-chip and the limiting factor for almost every kernel you will ever write.
- **anti_patterns:**
  - "More memory = better" — wrong; the goal is to read HBM **less**, not buy more of it
  - Shared memory is a kind of cache — wrong; it is a programmer-managed scratchpad and the GPU will not fill it for you
  - L2 cache helps everything — wrong; only when access patterns are friendly
- **kernel_challenge:** Given two kernels that compute the same result, predict which is faster from the access pattern alone (no profiling), then verify.
- **mastery_signals:** Can name the latency/bandwidth order of registers > shared > L2 > HBM without hesitating; can estimate a kernel's memory traffic in bytes.

### M03. Coalesced memory access

- **phase:** 1
- **prereqs:** M02
- **mental_model_target:** Neighboring threads should read neighboring bytes; if they don't, you pay for every cache line you touch.
- **anti_patterns:**
  - "I'm reading the same number of elements, so cost should be the same" — wrong; strided vs contiguous can differ by 10x
  - Transposing a matrix is free because it's just an index swap — wrong; the access pattern reverses coalescing
  - Using `float4` always helps — wrong; only when alignment and pattern cooperate
- **kernel_challenge:** Write two versions of a matrix transpose — one coalesced on read, one coalesced on write — and explain which is faster and why the obvious one is the slow one.
- **mastery_signals:** Can spot a strided access in code by eye; can rewrite a kernel for coalescing without prompting.

### M04. Occupancy and the parallelism tradeoff

- **phase:** 1
- **prereqs:** M01, M02
- **mental_model_target:** A bigger tile gives more reuse but uses more registers and shared memory, which means fewer concurrent programs; the optimum is rarely the largest tile.
- **anti_patterns:**
  - "Higher occupancy = faster" — wrong; many top kernels run at 25-50% occupancy
  - "Bigger blocks = better" — wrong; bigger blocks evict each other from on-chip resources
  - Occupancy is a goal — wrong; it is a constraint
- **kernel_challenge:** Given a kernel's register and shared-memory budget, calculate the maximum concurrent programs per SM; then sweep the block size in a Triton autotune config and explain the resulting occupancy curve.
- **mastery_signals:** Can read a Triton `num_warps` / `BLOCK_SIZE` autotune output and predict the winner before running.

---

## Phase 2 — The optimization toolkit

### M05. Tiling

- **phase:** 2
- **prereqs:** M02, M03, M04
- **mental_model_target:** Load a chunk of data into fast memory once, do as much math on it as possible, then move on; tile size is a knob you tune against reuse and occupancy.
- **anti_patterns:**
  - Tiling is about computation order — wrong; it is about **when data lives where**
  - Bigger tiles are always more efficient — wrong; constrained by registers and shared memory
  - Tiling only matters for matmul — wrong; reductions, convolutions, and attention all tile differently
- **kernel_challenge:** Write a tiled matmul in Triton (32x32x32 then 64x64x32). Predict the speedup over a naive matmul before profiling.
- **mastery_signals:** Can sketch a tile schedule on paper; can explain why tile dimensions interact with the inner reduction loop.

### M06. Kernel fusion

- **phase:** 2
- **prereqs:** M02, M05
- **mental_model_target:** Every kernel boundary forces a round-trip to HBM; fusing N kernels saves N-1 round-trips.
- **anti_patterns:**
  - Fusion always wins — wrong; fusing kernels that need different launch shapes can hurt occupancy
  - Fusion is just inlining — wrong; you must redesign the loop structure
  - "PyTorch already fuses, so I don't need to think about it" — wrong; the inductor only handles certain patterns
- **kernel_challenge:** Compose `matmul → bias → GELU → dropout` as four PyTorch ops, then as one Triton kernel. Measure the speedup and explain it in bytes-saved, not microseconds-saved.
- **mastery_signals:** Can quote the HBM-traffic saving from fusion in bytes; can identify which fusions break occupancy.

### M07. Arithmetic intensity (the roofline)

- **phase:** 2
- **prereqs:** M02, M06
- **mental_model_target:** FLOPs per byte moved is the single number that tells you whether you are memory-bound or compute-bound; below the ridge, only memory tricks help.
- **anti_patterns:**
  - "Faster GPU = faster kernel" — wrong; if you are memory-bound, only HBM bandwidth matters
  - Arithmetic intensity is fixed by the algorithm — wrong; tiling and fusion change it
  - Compute-bound means efficient — wrong; you can be compute-bound on the wrong compute
- **kernel_challenge:** Compute the arithmetic intensity of (a) vector add, (b) softmax, (c) matmul tile 64x64x64. Place each on a roofline. Predict speedup achievable by fusion for each.
- **mastery_signals:** Can compute FLOPs/byte for a kernel from its loop structure alone.

---

## Phase 3 — Deep-learning specific kernels

### M08. Softmax (numerical stability + reduction patterns)

- **phase:** 3
- **prereqs:** M01, M02
- **mental_model_target:** A softmax is a two-pass reduction (max, then sum-of-exp) that you must fuse to avoid two HBM round-trips; the max-subtraction trick is a numerical-stability requirement, not an optimization.
- **anti_patterns:**
  - Softmax is one op — wrong; it is at least two reductions stitched together
  - The max-subtraction is for speed — wrong; it is for not exploding `exp` into infinity
  - Online softmax is fancy — wrong; it is the same softmax computed in one pass
- **kernel_challenge:** Implement a fused softmax in Triton with the max-subtraction. Then implement the **online** softmax (one pass over the row) and explain the running-state update rule.
- **mastery_signals:** Can derive the online-softmax update rule on paper; can identify when the row exceeds shared memory and needs streaming.

### M09. LayerNorm (welford and fused affine)

- **phase:** 3
- **prereqs:** M08
- **mental_model_target:** LayerNorm is two reductions (mean, variance) plus an elementwise affine — naive code reads the row twice; fused code reads it once.
- **anti_patterns:**
  - Compute variance as `E[x^2] - E[x]^2` — wrong in fp16; loses catastrophic precision
  - Backward pass is a separate kernel — wrong in modern training; fuse it
  - Affine parameters are negligible — wrong; their load pattern can dominate
- **kernel_challenge:** Implement a fused LayerNorm forward in Triton using a numerically stable variance update. Profile against `torch.nn.LayerNorm`.
- **mastery_signals:** Can explain why Welford's algorithm exists; can write the backward pass on paper.

### M10. Tensor layouts and strides

- **phase:** 3
- **prereqs:** M03
- **mental_model_target:** A tensor is a pointer + a shape + a stride; two tensors with the same shape but different strides have completely different performance characteristics.
- **anti_patterns:**
  - A transpose is a copy — wrong in PyTorch; it is a stride-only operation
  - Contiguous and non-contiguous perform similarly — wrong by orders of magnitude
  - `view()` and `reshape()` are interchangeable — wrong; `view()` requires contiguous
- **kernel_challenge:** Given a tensor `(B, H, N, D)` produced four different ways (permute, transpose, `view`, fresh allocation), predict which Triton kernel will be fastest and why.
- **mastery_signals:** Can read a stride tuple and tell you the memory layout.

### M11. Naive attention → FlashAttention (the capstone)

- **phase:** 3
- **prereqs:** M05, M06, M07, M08, M10
- **mental_model_target:** FlashAttention is not a new algorithm — it is the same attention computed without materializing the N×N matrix in HBM by tiling QKV and folding the online softmax through the tiles.
- **anti_patterns:**
  - FlashAttention is faster because it has fewer FLOPs — wrong; it does the **same or more** FLOPs
  - FlashAttention requires special hardware — wrong; the idea works on any GPU with shared memory
  - The win is from fp16 — wrong; the win is from not writing the N×N attention matrix to HBM
- **kernel_challenge:** Implement a tiled attention forward in Triton without materializing the full attention matrix. Reproduce the online-softmax fold from M08 inside the tile loop.
- **mastery_signals:** Can derive the FlashAttention update rule from the M08 online softmax in 5 minutes; can explain causal masking as a tile-skip optimization.

---

## Phase 4 — Advanced GPU engineering

### M12. Synchronization and barriers in Triton

- **phase:** 4
- **prereqs:** M05
- **mental_model_target:** Triton hides most CUDA synchronization, but the moment you cooperate across programs (atomics, multi-stage pipelines) you re-enter the world of races, barriers, and ordering.
- **anti_patterns:**
  - Triton has no races — wrong; atomics and persistent kernels reintroduce them
  - `tl.atomic_add` is free — wrong; contention serializes it
  - A barrier is a synchronization primitive — wrong inside Triton; it is a fence on shared memory
- **kernel_challenge:** Write a histogram kernel two ways: naive `atomic_add` to global memory vs per-block private histograms followed by reduction. Explain when each wins.
- **mastery_signals:** Can predict whether a race exists by reading the kernel; can choose between atomics and reductions on first look.

### M13. Warp divergence and predication

- **phase:** 4
- **prereqs:** M01
- **mental_model_target:** Branches inside a warp serialize the two paths; predication and masking remove the branch entirely and run both paths at full throughput.
- **anti_patterns:**
  - `if`/`else` is a branch — wrong inside a warp; both arms execute and the inactive threads idle
  - Predication is always faster — wrong; if one path is tiny and the other huge, true branching wins
  - Branchless code is more readable — wrong; it is a performance tool, not a style choice
- **kernel_challenge:** Take a kernel with a data-dependent `if`, rewrite it as a mask, and measure both. Identify the regime where each wins.
- **mastery_signals:** Can spot a divergence-prone branch by eye; can convert it to a mask without prompting.

### M14. Async memory movement and pipelining

- **phase:** 4
- **prereqs:** M05, M07
- **mental_model_target:** Modern GPUs let you start the next tile's HBM load while computing on the current tile; a well-pipelined kernel keeps both the math units and the memory pipe saturated at the same time.
- **anti_patterns:**
  - Async loads happen automatically — wrong on most GPUs; the compiler needs the right shape
  - More pipeline stages = better — wrong; each stage costs shared memory
  - cp.async is a CUDA thing — wrong; Triton exposes it through `num_stages`
- **kernel_challenge:** Take the tiled matmul from M05 and add `num_stages=3`. Profile and explain the latency-hiding visible on the timeline.
- **mastery_signals:** Can read a profile timeline and identify whether compute and memory are overlapping.

### M15. Quantization kernels (int8 / fp8)

- **phase:** 4
- **prereqs:** M06, M07
- **mental_model_target:** Quantization wins because it halves or quarters HBM traffic; the dequant arithmetic is almost free if you fuse it into the consuming kernel.
- **anti_patterns:**
  - Quantization is a precision tradeoff — wrong primarily; it is a memory-traffic tradeoff that happens to lose precision
  - Quantize the weights only — wrong for inference latency; activations matter too
  - Per-tensor scales are good enough — wrong for modern LLMs; per-channel and per-group exist for a reason
- **kernel_challenge:** Write a fused dequant-then-matmul Triton kernel for int8 weights and fp16 activations. Compare bandwidth vs the fp16-weights baseline.
- **mastery_signals:** Can explain the bandwidth math; can choose between per-tensor, per-channel, and per-group scales for a given model.

### M16. Profiling-driven optimization

- **phase:** 4
- **prereqs:** M02, M07
- **mental_model_target:** GPU performance is counterintuitive; measure with Nsight Systems (whole-program timeline) and Nsight Compute (per-kernel metrics) before believing any speedup claim.
- **anti_patterns:**
  - Timing with `cuda.Event` is enough — wrong; it tells you the *when* but not the *why*
  - Higher occupancy means faster — wrong (re: M04)
  - The first profile is the truth — wrong; warm-up runs, autotune caches, and thermal effects all lie
- **kernel_challenge:** Take any kernel from M05-M15 and profile it. Identify whether it is memory-bound, compute-bound, or latency-bound. Propose one change and predict the magnitude of the speedup. Then verify.
- **mastery_signals:** Can read Nsight Compute "SM Throughput" and "Memory Throughput" and decide what to optimize next.

---

## Sequencing rules

1. **Prereqs are hard.** The orchestrator refuses to start a module if its `prereqs` list contains any module not marked `mastered` or `acceptable` in `learner-state.json`.
2. **Modules within a phase are mostly orderable.** M01 → M02 → M03 → M04 is rigid. M08 ↔ M09 ↔ M10 are flexible.
3. **Phase 3 capstone is M11 (FlashAttention).** Reaching it is the milestone for "ready for real kernel work."
4. **Phase 4 modules are independent of each other** but depend on Phase 2 maturity. They can be done in any order.

## Per-module success criteria

A module is `mastered` when **all four** are true:

1. The learner passed the kernel challenge with a working, profiled solution.
2. The learner correctly answered ≥75% of the gamified challenges from `challenge-designer`.
3. The learner can articulate the `mental_model_target` in their own words during the assessment phase.
4. The learner did not repeat an anti-pattern from this module's `anti_patterns` list in their kernel.

`acceptable` if (1) and any two of (2-4). Otherwise `revisit`.
