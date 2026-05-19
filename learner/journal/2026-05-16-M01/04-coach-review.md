---
module: M01
written_for: kernel-coach stage
kernel_path: kernel-attempt.py
voice: strategist
---

# Coach review: M01 vector-add U-curve

## What the learner shipped

The artifact under review is `kernel-attempt.py`, a self-contained Colab cell containing the `add_one` kernel, a benchmarking harness around `triton.testing.do_bench`, a sweep across six block sizes, a matplotlib plot, and a correctness check. It ran end to end on a Colab T4 free-tier GPU and produced the throughput table reproduced in `03-challenges.md`.

## Predicted performance, before measurement

The learner committed: peak at BLOCK=128, left side stronger than right side, with the curve as an inverted U. The right-side mechanism named: phase-correlated stalls reducing block-timeline diversity at large block sizes. The left-side mechanism named: full occupancy at BLOCK=64, half occupancy at BLOCK=32, with block-timeline diversity expected to compensate for the lower occupancy.

## Line-by-line

The kernel body is the canonical M01 idiomatic form. There is no line to fix:

```python
@triton.jit
def add_one(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid     = tl.program_id(0)                      # block id; one program per grid slot
    offsets = pid * BLOCK + tl.arange(0, BLOCK)     # vector of BLOCK global indices
    mask    = offsets < N                           # tail-safe boolean vector
    x       = tl.load(X_ptr + offsets, mask=mask)   # coalesced 128-byte transactions
    tl.store(Y_ptr + offsets, x + 1.0, mask=mask)   # coalesced store, same shape
```

Five observations on the kernel itself:

1. **No per-element loop.** AP2 (threads are independent CPU-style workers) is fully avoided. The threads collectively are the loop.
2. **Coalesced load.** `offsets` is contiguous within a block, so the 32 lanes of each warp request 32 adjacent 4-byte floats per cycle. The hardware fulfils them as a single 128-byte transaction. M03 will dwell on this; the kernel is already correct here.
3. **Coalesced store.** Same shape on the write side. No write-side strided pattern.
4. **Tail mask.** `mask = offsets < N` is the canonical tail-safe form. With `triton.cdiv(N, BLOCK)` blocks, the last block has trailing lanes past the end of the array; they are masked off correctly.
5. **`BLOCK: tl.constexpr`.** The compile-time annotation is correctly applied. Triton will specialize the compiled binary per BLOCK value, which is why each row of the sweep produces a separate compilation.

Harness observations:

- `triton.testing.do_bench` with `warmup=25, rep=200` is the right shape. Warm-up matters because the first call pays the JIT-compile cost and the autotune cache cost; without warm-up the BLOCK=32 row would be hundreds of milliseconds worse than the steady-state number.
- Bytes-moved accounted as `2 * N * 4` (one read of x, one write of y, four bytes per float32). This is correct for a memory-bound elementwise kernel.
- The correctness check at the bottom (`torch.testing.assert_close`) confirms the kernel produces `x + 1.0` and not garbage. Always include this in a benchmark harness.

## Predicted-performance: the gap between intuition and the chip

The learner's prediction matched the canonical model on three counts: the peak at BLOCK=128, the monotonic right-side decay, and the inverted-U shape. The prediction missed in one specific way: the left side collapsed harder than expected.

**Measured ranking:** 128 (243.8 GB/s) > 256 (242.0) > 512 (233.0) > 1024 (229.1) > 64 (174.9) > 32 (71.2).

**Predicted ranking:** 128 > 64 > 32 > 256 > 512 > 1024.

Two specific gaps:

| Configuration | Predicted | Measured | Gap |
|---|---|---|---|
| BLOCK=32 | 3rd | 6th (last) | The learner expected 16 block-timelines to compensate for half occupancy. The chip says: not at this dispatch volume. |
| BLOCK=64 | 2nd | 5th | The learner expected full warp occupancy (16 blocks × 2 warps = 32 warps = T4 cap) to put this near the peak. The chip says: full occupancy on paper, dispatch-bound in practice. |

The third mechanism the prediction did not include: **dispatch overhead**. At BLOCK=32, the grid dispatches **524,288** blocks. At BLOCK=64, **262,144**. At BLOCK=128, **131,072**. Each dispatch is cheap individually but the cumulative grid-scheduler work becomes the binding cost when each block does only a handful of operations. The kernel transitions from memory-bound to dispatch-bound. The math units idle waiting for the grid scheduler to feed in the next block's warps, even though warp-occupancy is full on paper.

This is the most important learning of M01 and it is one that the lesson did not prepare the learner for. The complete U-curve has three mechanisms, not two:

1. **Left ramp (extreme small BLOCK):** dispatch overhead dominates. Also half occupancy at BLOCK=32 specifically (max-blocks cap binds before max-warps cap).
2. **Peak (~128-256 on T4):** dispatch count manageable, full occupancy, enough block-timelines for phase decorrelation.
3. **Right tail (large BLOCK):** fewer resident blocks, phase-correlated stalls increase, throughput degrades gently because vector-add is short and the correlation cost is small.

The right tail degraded only 6% on this hardware (243.8 → 229.1) because the kernel does so little work per element that even one resident block can saturate HBM. On kernels with shared-memory pressure (M05 onward) the right tail will become much steeper, because the resource-budget cliff binds before the warp cap does. M01 saw a soft right tail and a sharp left tail; M05 will see the inverse for the same reasons.

## What the kernel got right that earns full credit

- Correct idiomatic form, no AP2 trap.
- Coalesced access on both ends, no AP3-adjacent left-tail intuition leaking into the kernel itself.
- Committed prediction before running. The prediction was wrong in a specific informative way. Trap-fall on "block-diversity compensates for low occupancy at extreme small BLOCK." This is the most valuable single data point of the session.
- Real measurement on real hardware, with a correctness check, with a plot. The boss challenge is satisfied.

## What to carry into M02 and beyond

- The kernel itself is correct. No revisions needed.
- The full U-curve has **three mechanisms**, not two. Carry the new framing forward: dispatch overhead is the third side of the cost equation.
- The phase-correlated / phase-decorrelated model is correct on the right side; it just needs the dispatch term to complete the picture on the left.
- For M02 (memory hierarchy), the same kernel will be analyzed in bytes-moved terms. The 243.8 GB/s peak on the T4 should be compared against the T4's theoretical peak HBM bandwidth (~320 GB/s). The kernel is hitting roughly 76% of peak, which is solid for an out-of-the-box Triton kernel on a free-tier GPU.
- Routing this to the profile walkthrough (`05-profile-walkthrough.md`) for the verdict line.

## Verdict

The kernel is a clean implementation. The U-curve was successfully reproduced. The prediction-vs-measurement gap surfaced a third mechanism that the lesson missed and that the learner has now internalized. The trap-fall on the left tail is logged as a named experience rather than a deficit, in line with the curriculum's animating principle.

You should profile this on a non-trivial kernel next. For vector-add the profile and the throughput-vs-block sweep are nearly the same artifact; the deeper profile patterns (memory-throughput-vs-compute-throughput, warp-stall reasons) will pay off starting in M05.
