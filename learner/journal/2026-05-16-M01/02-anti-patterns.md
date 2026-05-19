---
module: M01
written_for: anti-pattern stage
anti_patterns_covered: 3
---

# What this is NOT

The lesson described what the GPU execution model **is** — a herd of cheap workers in lockstep groups of 32, organized into independent blocks. Here is what it is **not** — the three most seductive misconceptions, each presented in its strongest form before being dismantled. Notice that each of these is a heuristic that *worked perfectly well on CPUs* and only collapses once you cross the warp boundary.

---

## Anti-pattern 1: "A GPU is a faster CPU with more cores"

### The plausible claim

"My laptop has 8 cores. An A100 has 6912 'CUDA cores'. So a GPU is just a CPU scaled up by ~1000×. If my code parallelizes well on 8 cores it should parallelize ~1000× better on 6912."

### Why it feels right

Every modern engineer has been trained on the cost model "more cores = faster, if your code is embarrassingly parallel." The CUDA marketing term **CUDA core** is genuinely misleading — it sounds like a CPU core: an autonomous unit that fetches an instruction stream, has its own branch predictor, and decides its own path through the code. If that were true, "GPU = faster CPU" would actually be the right model.

### Apparent supporting evidence

NVIDIA's own marketing pages call them "CUDA cores" and quote core counts as if they were comparable to CPU cores. Wikipedia tables put "cores" in the same column for CPUs and GPUs. Many introductory tutorials say "a GPU is like a CPU with thousands of cores." The phrase appears in textbooks. (This is real folklore, not hypothetical.)

### Where it breaks

A "CUDA core" is **not** an autonomous core. It is closer to a single lane in a 32-wide SIMD unit. The 32 lanes do not independently fetch instructions — they share one fetch and one decode and one program counter. The moment your two CPU cores would have happily run two different functions in parallel, your 32 "CUDA cores" inside one warp either run *the same* function or pay double for both.

Threshold: the model is approximately right when (a) every group of 32 adjacent threads needs to do the *same work*, and (b) work is split across blocks. The moment those two conditions break — different threads need different code paths, or blocks need to coordinate — the "lots of independent cores" picture predicts speed that you will never measure.

### A counterfactual that proves it

Take the 32-element vector add from the worked example and modify it: `y[i] = x[i] + 1.0` if `i` is even, `y[i] = x[i] * 2.0` if `i` is odd. On a 16-core CPU this is ~free — each core handles a chunk and doesn't care about its neighbors' paths. On a GPU inside one warp, half the threads idle while the other half runs `+1`, then they swap. You did exactly 32 elements of work; the warp paid for 64. The CPU model predicts unchanged speed; reality is ~2× slower than the unbranched version.

### The correction in one line

> A GPU is **not** thousands of independent cores; it is hundreds of SIMD lanes organized into warps of 32, plus a scheduler that hides memory latency by swapping warps. The "core count" is a lane count, not a core count.

---

## Anti-pattern 2: "Each thread is independent"

### The plausible claim

"I write a thread function. The runtime launches N copies of it. Each copy has its own thread index and runs to completion on its own. They're isolated workers — that's the whole point of parallelism."

### Why it feels right

This is **exactly** true on a CPU. `std::thread`, `pthread`, `goroutine`, Python's `threading` — all of these give you genuinely independent execution. Each has its own program counter, its own register file, its own ability to take a different code path. The mental model "I wrote one function, the OS runs N copies independently" has decades of correct experience behind it. Carrying it onto the GPU is the most natural thing in the world.

### Apparent supporting evidence

Triton's API genuinely looks like this. You write `@triton.jit def kernel(...)` and the launcher takes a grid. Mentally there is "one function, many copies." Even CUDA's `threadIdx.x` reads like "the OS gave me an index, I'll do my piece." Nothing in the syntax warns you that a hidden invariant — same-instruction-every-cycle inside groups of 32 — is being enforced under the floor.

### Where it breaks

Inside a warp (the rowing crew), the 32 threads share a single program counter. The compiler and hardware enforce that all 32 execute the same instruction at the same cycle. The moment your code wants thread 0 to do one thing and thread 1 to do another, the hardware does not run them in parallel — it serializes both code paths through the warp, masking off the inactive threads on each pass. That serialization is invisible in your code; it shows up only in profile data and in performance you cannot explain.

The boundary: independence is a property of **blocks**, not of threads. Different blocks really are independent — different food trucks, no shared instruction stream. Different threads in different warps within the same block have a *partial* independence (they can be at different instructions, but they share resources and barriers). Threads within the **same warp** have zero independence at the ISA level.

### A counterfactual that proves it

Imagine a tree-search kernel where each "worker" pops a node off a queue and explores its children. On a CPU thread pool this is the canonical embarrassingly-parallel pattern. On a GPU you would write one thread per worker, launch 4096 threads, and benchmark. You would find that branches in the tree make warps diverge wildly — thread 0 in a warp is deep in the left subtree while thread 1 is shallow in the right — and the warp pays for every branch's path serially. The CPU intuition predicts a 4096× speedup; reality on a GPU is maybe 4× because each warp is doing the work of one effective thread. The redesign that fixes this — gathering work back into uniform batches before re-dispatching — only makes sense if you know threads aren't independent in the first place.

### The correction in one line

> Threads within a warp share one program counter. A warp, not a thread, is the unit of independent control flow. Blocks are independent; threads-in-a-warp are oars on the same boat.

---

## Anti-pattern 3: "More threads = more parallelism"

### The plausible claim

"The GPU has thousands of lanes. If I'm only using a few hundred threads I'm wasting hardware. So I should always launch as many threads as possible — bigger block size, more blocks, more total threads — until something breaks. Throughput is monotonic in thread count."

### Why it feels right

Two reasons. First, every distributed-systems heuristic you've ever learned says "more workers = more throughput, up to your bottleneck." Second, the warmup behavior on a GPU often *does* show this — at very low thread counts you genuinely are underutilizing the chip, and adding threads helps linearly for a while. That early-regime linearity gets extrapolated mentally into "more is always better."

### Apparent supporting evidence

If you sweep block size from 32 to 128 on a memory-bound kernel like vector add, throughput goes up monotonically. You hit 128 threads/block and you're at 90% of HBM bandwidth. You see the early ramp, conclude "the trend is clear," and bump to 1024 or 4096. You might run a small benchmark that *does* improve up to 256 and assume the trend extends.

### Where it breaks

Each thread costs **registers** (a fixed-size on-chip storage pool per SM) and shares the block's **shared memory** (also a fixed pool per SM). A bigger block claims more of these per-block resources. Past a certain block size, only **one block** fits on an SM at a time. With only one block resident, the SM can't hide memory latency by swapping to another block when this one stalls on a load — and that swap-to-hide-latency is the entire reason you wanted lots of in-flight work in the first place.

The boundary, named precisely: the per-block resource claim (registers × threads + shared memory) must let at least 2-4 blocks live on an SM simultaneously for latency hiding to work. The exact threshold is hardware-specific (~64KB registers per SM on A100, ~100KB shared memory per SM on H100 — both numbers move). The shape of the resulting performance-vs-block-size curve is a **U** (or an inverted-U for throughput): tiny blocks underutilize, huge blocks evict their neighbors and lose latency hiding, the optimum is in the middle.

### A counterfactual that proves it

Take the vector add and sweep block sizes 32, 128, 1024, 4096 on a kernel that uses a moderate amount of shared memory per block. You will observe roughly: 32 is slow (too few warps to hide latency); 128 is near-optimal; 1024 starts plateauing; 4096 *regresses* because only one such block fits per SM and the SM can no longer hide HBM latency by swapping to a sibling block. The "more threads = faster" prediction would extrapolate the 32→128 ramp out to 4096; reality bends the curve back down. This is the experiment your kernel_challenge for this module will actually walk through.

### The correction in one line

> Throughput is **not** monotonic in thread count. Past the per-SM resource budget, more threads per block means fewer concurrent blocks, which kills latency hiding. The optimum is a tradeoff, almost never the maximum.

---

## What you should now be alert to

Code or reasoning patterns that should make you stop and ask "wait, is this one of the anti-patterns?":

- [ ] You catch yourself comparing CUDA core counts to CPU core counts as if they were the same thing. (AP1)
- [ ] You catch yourself writing `if/else` on a thread-id-dependent condition without first asking "will the two branches end up in the same warp?". (AP2)
- [ ] You catch yourself reasoning "this thread does its piece, that thread does its piece" without thinking about which threads are co-located in the same warp. (AP2)
- [ ] You catch yourself reflexively bumping block size higher because "more parallelism is better." (AP3)
- [ ] You catch yourself ignoring per-block register and shared-memory usage when picking block size. (AP3)
- [ ] You measure a speedup at 128 threads/block and extrapolate that 1024 must be even better, without measuring. (AP3)

## Handoff to the next stage

The challenge-designer will now build problems where each wrong-but-tempting answer is one of these three anti-patterns wearing a disguise. If you find yourself nodding along to a wrong option, that's data — it tells you which trap still has a grip.
