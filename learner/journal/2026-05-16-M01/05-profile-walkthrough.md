---
module: M01
written_for: profiler-mentor stage
profile_source: triton.testing.do_bench throughput sweep
hardware: NVIDIA T4 (Colab free tier)
voice: strategist
---

# Profile walkthrough: M01 vector-add on T4

## What the profile actually is

The "profile" for this kernel is not an Nsight Compute report. It is the throughput-vs-block-size sweep produced by `triton.testing.do_bench`. The depth M01 needs lives entirely in this measurement; richer profiling enters the curriculum in M16 and is reserved for kernels with non-trivial structure. For a vector-add, the sweep is sufficient.

The numbers:

| BLOCK | grid blocks | throughput (GB/s) | fraction of T4 peak HBM (~320 GB/s) |
|---|---|---|---|
| 32 | 524,288 | 71.2 | 22% |
| 64 | 262,144 | 174.9 | 55% |
| 128 | 131,072 | **243.8** | **76%** |
| 256 | 65,536 | 242.0 | 76% |
| 512 | 32,768 | 233.0 | 73% |
| 1024 | 16,384 | 229.1 | 72% |

## Reading the curve

**Peak utilization at 76%.** The kernel reaches 76% of the T4's spec-sheet HBM bandwidth at BLOCK=128. Out-of-the-box Triton kernels typically land in the 70-85% range on memory-bound elementwise ops without further tuning. The remaining 24% is some combination of (a) HBM bandwidth specs being optimistic relative to sustained measurement, (b) tail-block masking overhead from `triton.cdiv` not dividing evenly, and (c) per-launch driver overhead amortized across the benchmark's repetitions.

**Three regimes, not two.** The lesson's U-curve framing names two mechanisms (left = under-occupancy, right = resource pressure / phase-correlated stalls). The measurement adds a third:

1. **Dispatch-bound regime (BLOCK 32, 64):** grid sizes in the hundreds of thousands. Per-block scheduling overhead dominates. The kernel transitions from memory-bound to dispatch-bound. Throughput at BLOCK=32 is 71 GB/s, which is 29% of peak. The SM scheduler is the bottleneck, not the memory controller.
2. **Memory-bound peak (BLOCK 128, 256):** dispatch overhead drops to manageable levels, full warp occupancy is maintained, the SM hits its real HBM bandwidth. Throughput plateaus at 243 GB/s.
3. **Phase-correlated regime (BLOCK 512, 1024):** fewer resident blocks, less block-timeline diversity. Throughput degrades gently (~6%) because vector-add is so short that even one resident block can saturate HBM. On a kernel with more arithmetic this degradation would be steeper.

## What this tells the learner about the mental model

The prediction-vs-measurement gap is the highest-signal piece of data in the session. The learner committed a two-mechanism U-curve (occupancy on the left, phase correlation on the right) and the chip revealed a three-mechanism U-curve (dispatch + occupancy on the left, occupancy + phase correlation in the middle, phase correlation on the right). The prediction was correct at the peak and on the right tail; it missed the left tail by misweighting block-timeline diversity against dispatch overhead.

The corrected mental model:

> Block size trades dispatch overhead, per-block resource use, and block-timeline diversity. The sweet spot is the smallest block-count that hits full warp occupancy without overpaying for dispatch. Block-timeline diversity is a real factor but it is subordinate to keeping the grid scheduler from becoming the bottleneck.

That sentence is what should be carried into M02 and beyond.

## What the curve cannot tell you, and what it could if you went deeper

A real Nsight Compute run on this kernel would expose:

- **SM Throughput** and **Memory Throughput** as separate percentages. For vector-add the gap between them is the answer to "memory-bound or compute-bound"; here it is unambiguously memory-bound, but the M16 framing will distinguish the two metrics explicitly.
- **Warp stall reasons.** Nsight would report the dominant stall reason as "Long Scoreboard" (waiting on global memory) for this kernel. Other stall reasons (Wait, Drain, Selected) would be near zero. M16 will introduce reading these breakdowns directly.
- **Achieved occupancy** as a precise number per block size. Today's sweep approximates this through throughput; M04 will compute it from first principles.

None of those would change the kernel's verdict. They would refine the *vocabulary* the learner uses to talk about the kernel.

## Verdict

**memory-bound** (with a dispatch-bound left tail).

The peak block size is in the 128-256 zone. The right tail degrades gracefully. The left tail degrades sharply. The kernel is a clean implementation hitting 76% of spec-peak HBM bandwidth, which is well within the expected range for an unoptimized Triton elementwise kernel on the T4.
