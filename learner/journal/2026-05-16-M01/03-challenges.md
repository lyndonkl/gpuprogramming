---
module: M01
written_for: gamified challenge stage
challenge_count: 8
total_points: 17
voice: strategist
micro_skills:
  - a. Identifies warp size (32) as fixed hardware, not a tuning knob
  - b. Predicts the cost of an `if`/`else` whose branches split a single warp
  - c. Separates block-level independence from thread-level lockstep within a warp
  - d. Predicts the U-shape of throughput against block size and names the mechanism on each side of the peak
  - e. Writes vectorized Triton (no per-element `for` loop), letting the threads collectively be the loop
trap_inventory:
  - { challenge_id: C01, distractor_A: "AP1 (CUDA core = CPU core)", distractor_C: "AP2 (block size = warp size)" }
  - { challenge_id: C02, distractor_A: "AP2 (threads in a block share a PC)" }
  - { challenge_id: C03, distractor_A: "AP1 (independent cores)", distractor_D: "AP2 (threads have independent control flow)" }
  - { challenge_id: C04, anti_pattern_likely_written: "AP2 (a Python for-loop over the block, one thread doing all the work)" }
  - { challenge_id: C05, common_wrong_ranking_1: "C > B > A maps to AP3 (bigger is better)", common_wrong_ranking_2: "A = B = C maps to 'throughput does not depend on shape', which is a hybrid of AP1 and AP3" }
  - { challenge_id: C06, anti_pattern_in_kernel: "AP3 (too-large block kills latency hiding)" }
  - { challenge_id: C07, both_sides_of_peak: "AP3 extrapolation breaks symmetrically on both sides of the peak" }
  - { challenge_id: C08, anti_patterns_to_watch: "AP1, AP2, AP3 all in play" }
---

# Challenges: M01 execution model

The lesson and the anti-patterns are now on the page. This file is the test bed for whether the mental model has landed. Eight challenges, ramping from warm-up to boss, total 17 points.

Rules of engagement:

- Answer in plain language. A guess labelled as a guess is more useful than a confident wrong answer dressed up.
- For every multiple-choice question, the prompt asks which option is *calling* to the learner before the final answer. The trap-call is the data, even if the learner ultimately picks the right answer.
- The orchestrator presents these one at a time and appends the learner's responses to a `## Learner answers` section at the foot of this file. The progress-assessor reads that section and scores.

---

## C01 [warm-up · 1 pt · trick question]

**Q:** On NVIDIA GPUs, the **warp size** is:

- A. Configurable per kernel, typically 32 or 64.
- B. Fixed at 32 by the hardware on every NVIDIA GPU shipped to date.
- C. Whatever the kernel sets as `BLOCK_SIZE` in Triton.
- D. 32 on consumer GPUs and 64 on datacenter GPUs.

**Answer key (do NOT show to learner):**
- Correct: **B**.
- Trap A: AP1 in disguise. The CPU instinct treats thread counts as configurable, so a sibling number "feels" tunable too.
- Trap C: AP2 in disguise. Conflates the *block* (which the programmer chooses) with the *warp* (which the hardware imposes). Programmer-chosen things look like programmer-chosen things; hardware-fixed things look the same in code. The lesson's "the boat is the unit of execution" sentence is the antidote.
- Trap D: folklore garbage. AMD GPUs historically used 64-wide wavefronts and the rumor seeps across vendor lines.
- Why correct: warp size has been 32 across every NVIDIA architecture, by design of the scheduler and memory subsystem. This is the lesson's "32 is hardware, not configurable."

---

## C02 [warm-up · 1 pt · trick question]

**Q:** A block contains 128 threads, organized as four warps of 32. At any single instant, can two of those warps be at different instructions?

- A. No. All threads in a block share one program counter.
- B. Yes. Warps within a block schedule independently. Only threads inside the same warp share a program counter.
- C. Only if the kernel calls `__syncthreads()` between them.
- D. Only on certain GPU architectures.

**Answer key:**
- Correct: **B**.
- Trap A: a sharper form of AP2. The student knows threads-in-a-warp share a PC and over-generalizes to threads-in-a-block. The rowing analogy stops at the boat; this distractor extends it incorrectly to the whole flotilla.
- Trap C: invented mechanism. `__syncthreads()` synchronizes at a barrier; it does not unify the program counters of separate warps.
- Trap D: hardware folklore.
- Why correct: independence is a property of **warps within a block**, not threads within a warp. Different warps can be at totally different parts of the kernel at the same instant; the SM's warp scheduler chooses which to advance.

---

## C03 [core · 2 pt · case study]

**Setup:**

```python
@triton.jit
def branchy_add(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid     = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask    = offsets < N
    x       = tl.load(X_ptr + offsets, mask=mask)
    even    = (offsets % 2 == 0)
    y       = tl.where(even, x * 2.0, x + 3.0)   # logically the same as if/else
    tl.store(Y_ptr + offsets, y, mask=mask)
```

Suppose this is launched with `BLOCK=32`, so the block is exactly one warp. The "logical" if/else is implemented through `tl.where`, which evaluates both expressions and selects.

**Q:** How does the warp-time cost of `tl.where(even, x*2, x+3)` compare to the cost of a hypothetical single-branch kernel that only computed `x * 2`?

- A. Same cost. The two arms run on independent CUDA cores in parallel.
- B. Roughly 2× the arithmetic work, because the warp evaluates both `x * 2` and `x + 3` for all lanes and then picks.
- C. The compiler eliminates the unused arm when half the lanes are even.
- D. Cost depends on the order in which lanes resolve their branches.

**Answer key:**
- Correct: **B**.
- Trap A: pure AP1. The reader believes a "CUDA core" is an autonomous CPU-like core that can take its own branch.
- Trap C: hopeful compiler folklore. `tl.where` is not a branch; both expressions are computed and one is selected per lane. The compiler cannot prove the unused arm is dead code at the warp level.
- Trap D: AP2 in disguise. Lanes don't "resolve their branches" because they don't have their own program counter.
- Why correct: with `tl.where`, both arms run for every lane, every cycle. The cost is the sum of both arms' arithmetic. A `tl.where` is the price paid for branchlessness; a real `if` on a warp-divergent condition pays the same price plus extra masking. Either way, free branching in the CPU sense does not exist inside a warp.

---

## C04 [core · 2 pt · kernel puzzle, fill-the-blank]

**Setup:**

```python
import triton
import triton.language as tl

@triton.jit
def add_one(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # YOUR CODE HERE
    # Constraints:
    #   - Compute `y[i] = x[i] + 1.0` for the slice of x owned by this block.
    #   - Use tl.arange and a mask for the tail; the kernel must be safe when N is not a multiple of BLOCK.
    #   - No Python `for` loop over elements. The threads collectively are the loop.
    # End YOUR CODE
```

**Q:** Fill in the four lines that make this kernel correct and idiomatic.

**Answer key:**
- Reference solution:
```python
offsets = pid * BLOCK + tl.arange(0, BLOCK)
mask    = offsets < N
x       = tl.load(X_ptr + offsets, mask=mask)
tl.store(Y_ptr + offsets, x + 1.0, mask=mask)
```
- Acceptable variants: combining the add into the store as `tl.store(Y_ptr + offsets, x + 1.0, mask=mask)` (above) or computing into a temporary first.
- Anti-pattern the learner likely writes instead: a `for i in range(BLOCK):` loop with explicit `tl.load(X_ptr + pid * BLOCK + i)` inside. This is AP2: the learner is treating one thread as a worker that should iterate. The correct mental shift is that the threads collectively are the loop; the `tl.arange` builds the index vector across the whole warp in one instruction.

---

## C05 [core · 2 pt · case study, which is fastest?]

**Setup:** Three implementations of a 1,000,000-element vector add. Same correctness. Different block sizes.

```python
# Kernel A
add_one[(1_000_000 // 32,)](x, y, N, BLOCK=32)

# Kernel B
add_one[(1_000_000 // 128,)](x, y, N, BLOCK=128)

# Kernel C
add_one[(1_000_000 // 4096,)](x, y, N, BLOCK=4096)
```

Assume the kernel body is the idiomatic version from C04. The target is a modern NVIDIA GPU (e.g., A100 or H100) where the kernel is memory-bound.

**Q:** Rank A, B, C by expected wall-clock throughput. Justify each ranking in one sentence.

**Answer key:**
- Correct ranking: **B > A > C** (B fastest, C slowest).
- Reasoning:
  - **B (BLOCK=128) wins.** Per-block resource use is modest, so multiple blocks fit per SM, and the warp scheduler has enough in-flight warps to hide HBM latency.
  - **A (BLOCK=32) is mid.** Only one warp per block. The warp scheduler still has multiple blocks on an SM, but per-block launch overhead is amortized across less work.
  - **C (BLOCK=4096) is worst.** One block claims so many registers and shared-memory cells that only one block fits per SM. When that single block stalls on a load, the SM has nothing to swap to, so latency is not hidden.
- Common wrong rankings:
  - **C > B > A** maps to AP3. "Bigger blocks are better" extrapolates the early ramp out past the resource budget.
  - **A = B = C** is a hybrid of AP1 and AP3. "Throughput depends on total work and bandwidth, not on shape." The lesson's mental-model-target sentence is exactly the rebuttal: the *shape* of the work is the performance.

---

## C06 [core · 2 pt · find-the-bug]

**Setup:** This kernel runs correctly and is roughly 3-5× slower than it could be on the same hardware.

```python
@triton.jit
def slow_add(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid     = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask    = offsets < N
    x       = tl.load(X_ptr + offsets, mask=mask)
    tl.store(Y_ptr + offsets, x + 1.0, mask=mask)

# Launched with:
slow_add[(N // 4096,)](x, y, N, BLOCK=4096)
```

**Q:** Identify the slowness bug by its anti-pattern name and propose the one-line fix. State the order-of-magnitude speedup expected from the fix.

**Answer key:**
- The bug: AP3, "more threads equals more parallelism." `BLOCK=4096` claims so many registers and shared-memory cells per block that only one block (often only one warp's worth of in-flight work) is resident per SM. The SM cannot hide HBM latency by swapping to a sibling block when this one stalls.
- The fix: change `BLOCK=4096` to `BLOCK=128` (or any value in the 128-256 sweet spot for memory-bound kernels) and adjust the grid accordingly.
- Predicted speedup: ~3-5× on a memory-bound vector add. Verifying it on the actual hardware is C08.

---

## C07 [stretch · 3 pt · case study, explain the curve]

**Setup:** The learner runs the C04 kernel across a sweep of block sizes on a single GPU. The measured throughput, in GB/s of HBM read plus write, is:

```
BLOCK=32:    180 GB/s
BLOCK=64:    400 GB/s
BLOCK=128:   650 GB/s   ← peak
BLOCK=256:   640 GB/s
BLOCK=512:   600 GB/s
BLOCK=1024:  500 GB/s
BLOCK=2048:  380 GB/s
BLOCK=4096:  280 GB/s
```

**Q:** Explain the shape of this curve to a CPU systems engineer who has never written a GPU kernel. Name the mechanism on the left of the peak and the mechanism on the right of the peak. Two short paragraphs.

**Answer key:**
- **Left of peak (BLOCK ≤ 128):** too few warps in flight per SM. Each block holds only one or a few warps. When a warp stalls on HBM, the SM has nothing to swap to and the math units idle. Per-block launch overhead also costs more in relative terms when the block is tiny.
- **Right of peak (BLOCK ≥ 256):** each block claims too many registers and too much shared memory. Fewer blocks fit concurrently on an SM. At BLOCK=4096 the SM holds a single block, so a memory stall on that one block stops the SM cold. Latency hiding collapses.
- **Peak (~128-256):** enough warps in flight to hide HBM latency, while per-block resource use is small enough that several blocks live on the same SM at once.
- Common wrong explanations:
  - "Bigger blocks always coalesce better" extrapolates AP3 into the right tail.
  - "Smaller blocks are always more efficient" inverts AP3 in the other direction.
- The takeaway sentence the learner should be able to produce unprompted: occupancy is a constraint, not a goal; the right block size is the smallest that keeps enough warps in flight to hide HBM latency.

---

## C08 [boss · 4 pt · kernel puzzle, write-and-measure]

**Setup:** This is the M01 kernel challenge from the curriculum. The learner produces (a) the kernel, (b) the harness, (c) a prediction, and (d) the measurement.

**Task:**
1. Implement the Triton `add_one` kernel from C04 in a file named `kernel-attempt.py`.
2. Write a Python harness that sweeps `BLOCK ∈ {32, 128, 1024, 4096}` and reports throughput in GB/s for a 16M-element float32 vector. Use `triton.testing.do_bench` or equivalent; warm-up runs are mandatory.
3. **Before running**, write a one-paragraph prediction of which block size will be fastest and why. State the predicted ranking explicitly.
4. Run the sweep, paste the numbers, and compare to the prediction.

**Answer key:**
- Reference kernel: the C04 idiomatic form.
- Reference harness: standard Triton benchmarking pattern (allocate `x`, `y`, warm up, time `do_bench` over several iterations, report bytes-moved divided by time).
- Expected ranking: BLOCK=128 fastest, BLOCK=32 next, BLOCK=1024 slower, BLOCK=4096 slowest. Order-of-magnitude separation is roughly 2-4× from peak to BLOCK=4096; the BLOCK=32 case is usually only 30-50% slower than the peak rather than worst.
- What earns full credit:
  1. The kernel itself avoids AP2 (no per-element loop, idiomatic vectorized form).
  2. The prediction is committed before running and references resource budgets per SM rather than thread counts in the abstract.
  3. The measured curve is a U (or an inverted-U for throughput) and the writeup names the mechanism on each side.
- What earns partial credit:
  - A correct kernel and harness without a prediction. Falling into AP3 in the prediction phase ("bigger is better") and then explaining the surprise after measurement still earns most of the points; the trap-fall is the lesson.

---

## Scoring rubric

| Total earned | Verdict |
|---|---|
| ≥ 13 of 17 (≈76%) **and** zero trap-falls on AP1, AP2, AP3 | **mastered** |
| 9 to 12 of 17 (≈53-71%), or one trap-fall | **acceptable** |
| ≤ 8 of 17 (<50%), or two or more trap-falls | **revisit** |

A *trap-fall* is recorded when the learner picks the wrong-but-tempting answer that the answer-key maps to a named anti-pattern, even if they later change their mind. The progress-assessor logs each trap-fall by anti-pattern label, so the cross-module signals catch which misconceptions still have a grip.

## Handoff

The orchestrator now runs the challenges live, appending the learner's answers to a `## Learner answers` section below. If C04 or C08 produces code, that code is saved to `kernel-attempt.py` in this session folder and routed to the kernel-coach for review.

---

## Learner answers

### C01

- **Trap-call:** A (configurable, typically 32 or 64).
- **Final answer:** B.
- **Justification:** "These are not configurable and are fixed for Nvidia."
- **Orchestrator notes:** Correct final answer. Trap-call A is the AP1 distractor (CPU-instinct, "thread-count-like things are configurable"). The learner named the seductive option before rejecting it, which is the desired signal pattern.

### C02

- **Trap-call:** A (no, all threads in a block share one program counter).
- **Final answer:** B.
- **Justification (verbatim):** "All threads within a warp share a program counter and thus are independant."
- **Orchestrator notes:** Final answer is correct. The verbatim justification contains a wording inversion that the learner identified as a typo when probed; the corrected statement was "they are dependent because they share a program counter," which matches the lesson. Probe-and-correction handled inline; no genuine misconception about the implication of sharing a PC. Trap-call A is logged because it was named and rejected, even though the learner ultimately had the implication right.

### C03

- **Trap-call:** A (same cost; two arms run on independent CUDA cores in parallel).
- **Final answer:** B.
- **Justification (verbatim):** "Given we do even, that means that it checks the x array index? Even if I am right, we did not go over this syntax clearly, so this is a confusing question."
- **Orchestrator notes:** Final answer is correct. The learner's parenthetical question is also correct: `even = (offsets % 2 == 0)` operates on the index vector, not on the values in `x`. The learner flagged the challenge design itself: the `tl.where` plus boolean-vector idiom was not introduced in the lesson explicitly. This is fair feedback against the challenge-designer's "reference solution must come from the lesson" rule and is recorded as a curriculum signal. Trap-call A is the AP1 distractor (independent CUDA cores), correctly named and rejected.
- **Curriculum-signal flag:** the M01 lesson should be amended to introduce `tl.where` and the boolean-vector-from-arange pattern, or C03's distractors should be restated without that idiom. Decision deferred to the progress-assessor and the curriculum maintainer.

### C04 (attempt 1)

- **Learner code (verbatim):**
  ```
  offsets = tlarrange(0, BLOCK)
  x = tl.load(X_prt)
  tl.store(Ypit + offsets)
  ```
- **Meta-comment:** "this is tough, we did not go over syntax at all."
- **Orchestrator notes:**
  - **What is right (and worth flagging):** the learner reached for `tl.arange`, `tl.load`, `tl.store` and did **not** reach for a `for i in range(BLOCK):` loop. That is the C04 trap (AP2, the per-element loop) avoided. This is the most important signal on this challenge and it is positive.
  - **What is missing:**
    1. `pid * BLOCK +` is absent from `offsets`. As written, every block computes the same `[0..BLOCK)` slice, so all blocks would overwrite block 0's range; tail blocks would never be touched.
    2. The `tl.load` argument lacks the `+ offsets` pointer arithmetic and the `mask`. As written it loads a single scalar from the base pointer.
    3. The `tl.store` is missing the value to store (`x + 1.0`) and the mask.
    4. Typos: `tlarrange` for `tl.arange`, `X_prt` for `X_ptr`, `Ypit` for `Y_ptr`. Noted as typos; not graded.
  - **Curriculum signal (repeated from C03):** the learner has now twice flagged "we did not go over the syntax." The M01 lesson's worked-example block does show this exact kernel, but the framing presents it as a worked example rather than as a writing exercise template. A short "writing it yourself" subsection in the lesson, or a brief syntax appendix, would close the gap. Decision deferred to the curriculum maintainer.
  - **Pedagogical move:** the learner was sent back to the worked example in `01-lesson.md` for a revision pass, with the four gaps named but not filled. Trap on AP2 was already avoided, so the revision is about wiring rather than mental model.

### C04 (attempt 2, after a line-by-line walkthrough was requested and provided)

- **Learner code (verbatim):**
  ```python
  offsets = pid * BLOCK + tl.arange(0, BLOCK)
  mask    = offsets < N
  x       = tl.load(X_ptr + offsets, mask=mask)
  tl.store(Y_ptr + offsets, x + 1.0, mask=mask)
  ```
- **Orchestrator notes:** Matches the reference solution line for line. Coalesced load, coalesced store, tail-safe mask, no per-element loop. AP2 was avoided on the first attempt; the second attempt closes the wiring gaps from the first. Full credit on C04.
- **Process note:** the learner asked for a line-by-line explanation of the canonical form before re-attempting. The explanation was provided in conversation and the second attempt reproduced the canonical form. This is a successful "syntax was the gap, not the mental model" trajectory and should be logged as such for the progress-assessor.

### C05

- **Final ranking (verbatim):** "B is better than A, which is better than C." i.e. **B > A > C**.
- **Justifications (verbatim):**
  - B vs A: "B is better than A because there is an ability to swap to a different warp when one is idle, whereas in A, if A goes idle, you're just waiting for it to continue."
  - C (rejected): "In C, you have too many warps assigned to a block... you're going to spend a lot of load time between them, which will slow down processing load time from HBM."
- **Orchestrator notes:** Final ranking matches the reference (B > A > C). C-rejection captures the AP3 trap correctly (the learner walked past "bigger is better"). B-over-A reasoning is qualitatively right but missed the precise mechanism, which is: at BLOCK=32, total in-flight warps per SM is capped at ~32 by the max-blocks-per-SM hardware limit (half occupancy); at BLOCK=128, multiple blocks fit on the SM with 4 warps each, hitting full ~64-warp occupancy. The learner's justification for C unravelled mid-sentence and triggered an extended clarifying-question pass on HBM, the memory hierarchy, and the per-SM resource budget that explains the U-curve.
- **Clarifying questions raised by the learner and answered in conversation:**
  - "What is a stall?" answered as a warp waiting on its next instruction's inputs, dominantly HBM load latency (400-800 cycles). Latency hiding lets the SM swap to another ready warp during the wait.
  - "What does 'one operation' mean at what level?" clarified that lockstep is a warp-level property only. Lane is one slot, warp is 32 lanes in lockstep, SM has multiple independent warp schedulers, GPU has many independent SMs.
  - "Is one thread = one position in the matrix?" answered as kernel-dependent. For vector add, yes. For matmul, no, one block handles one tile and threads inside the block share the tile's work. The unifying rule is "partition your output, map partitions to blocks, map sub-partitions to threads."
  - "What does HBM stand for and is it like global memory?" defined HBM as High Bandwidth Memory, the GPU's off-chip main memory, identical to "global memory" in CUDA terminology. Distinguished from shared memory (per-block on-chip scratch) and from L1/L2 caches (automatic on-chip caching).
  - "Why isn't more warps per block always better?" answered with the per-SM resource budget mechanism: total in-flight warps = (warps per block) × (resident blocks per SM); both factors are bounded by hardware; past the block-size where resource pressure forces one resident block per SM, the second factor collapses to one and adding warps per block no longer increases occupancy and removes the block-swap option.
- **Signals for the progress-assessor:**
  - **Strong:** correct ranking, correct trap-rejection on AP3, willingness to ask grounding questions rather than guess past confusion.
  - **Weak spot to record:** initial mechanism statement for B-over-A focused on "swap when idle" without naming the in-flight-warps-per-SM math. The mental model needs one more pass through the resource-budget framing in M04 to be fully internalized.
  - **No trap-falls** recorded on AP1 / AP2 / AP3 across C01 through C05.

### C06

- **Anti-pattern named (verbatim):** "AP3 because assuming more threads per block is faster."
- **One-line fix (verbatim):** "Runs near peak would be about 256, so 128 threads per block."
- **Speedup estimate (verbatim):** "two- to three times speed up."
- **Orchestrator notes:** AP3 named correctly. Fix value is in the sweet-spot range (128 or 256 are both acceptable; the canonical answer says 128). Speedup estimate slightly low; the canonical answer is 3-5× rather than 2-3× because BLOCK=4096 is so far over the cliff that the SM is starved, not merely sub-optimal. Counted as correct with a minor calibration note. No trap-fall on this challenge.
- **Follow-up confusion the learner surfaced and that drove an extended explanation in conversation:** "What is the limiting factor when adding more threads per block? Is it shared memory? Why is there a speedup at all?" Addressed with the "five hardware caps" framing and the food-truck-per-resource-budget analogy in the next turn. Flagged as the same weak spot recorded under C05 (resource-budget mechanism needs one more pass in M04 to fully internalize).

### C07

- **Verdict:** committed by the learner after a long Socratic pass. The learner did not produce a clean two-paragraph written commit; they arrived at the model through dialogue across roughly 12 exchanges and signaled "commit" once the phase-correlated / phase-decorrelated model felt locked.
- **Final model the learner reproduced verbatim (paraphrased from their last solid statement):** "BLOCK=1024 puts one block on the SM with 32 phase-correlated warps. BLOCK=128 puts 16 blocks on the SM with 4 warps each; the 4 warps inside one block are phase-correlated with each other, but the 16 blocks are phase-decorrelated. That is why BLOCK=128 wins: 16 independent stall-clocks instead of 1."
- **Left side of the U (the part the learner had earlier):** small blocks (BLOCK=32) hit the max-blocks-per-SM cap at 32, with only 1 warp per block, total in-flight warps = 32, half occupancy.
- **Right side of the U (the part that required the trap to be named explicitly):** large blocks (BLOCK=1024) host only 1-2 blocks per SM due to the per-block warp claim and register budget. Inside one block the warps are phase-correlated (same start cycle, same straight-line kernel, nothing to spread them apart), so they all stall on HBM at roughly the same cycle. The SM has no ready warp to switch to and the math units idle.
- **The trap-fall that drove the long pass:** the learner repeatedly reasoned "32 warps in one block must be better than 1 warp in many blocks, because more warps = more candidates for the scheduler." This is the AP3-adjacent intuition. It was named explicitly and resolved by introducing "phase-correlated stalls" as the mechanism. Logged as a trap-fall on a *related-but-not-named* misconception: "more warps inside the same block buys you the same latency hiding as more warps across blocks." This belongs in the cross-module weak-spots list as "block diversity vs warp count" confusion.
- **Auxiliary first-principles thread the learner requested mid-challenge:** what a chip is, what an SM is, what HBM is, what a register slot is, where the limits come from. Answered in conversation, then collapsed to the L3-altitude minimum-set ("five concepts, three idioms, five numbers") at the learner's request. The altitude-map answer should be hoisted into the M01 lesson on a future revision; it is the single most useful piece of scaffolding produced in this session.
- **Auxiliary syntax thread:** the learner asked why two pointers (X and Y) instead of one, what a pointer actually is, what each launch argument means, and why the language requires explicit `N // BLOCK` rather than auto-deriving the grid. All addressed in conversation. Flagged for a "Triton launch syntax" appendix to the M01 lesson.
- **Signals for the progress-assessor:**
  - **Strong:** the learner refused to nod past confusion and kept asking grounding questions until the mental model was self-consistent. This is the experiential-learning style firing on all cylinders.
  - **Trap-fall logged:** "more warps inside a block = more independent latency hiding" (AP3-adjacent). Resolved in-session but should be re-surfaced in M04 when occupancy is the explicit topic.
  - **Curriculum signals to feed back to the curriculum maintainer:**
    1. M01 lesson needs an altitude-map appendix (L1 through L5, with L3 marked as the working altitude).
    2. M01 lesson needs a Triton launch-syntax appendix (the pointer / N / BLOCK / grid decomposition).
    3. The phase-correlated vs phase-decorrelated framing for the U-curve is not in the lesson and is the single concept that finally unlocked the right side of the curve for this learner. It belongs in the lesson or in M04.
    4. C03's use of `tl.where` and the boolean-vector-from-arange idiom should be introduced in the lesson or removed from the challenge.
    5. **The biggest gap, surfaced by C08:** the curriculum has no "how to actually run a Triton kernel" onramp. The M01 lesson is intuition-first and the C08 boss challenge asks the learner to install dependencies, write a harness, and benchmark on real hardware, with no scaffolding in between. The learner is correct to call this out as ridiculous. M01 needs either (a) a "Setting up Triton" appendix covering Colab / Modal / a local PyTorch+Triton install, OR (b) a kernel-runner skill the orchestrator can spawn that wraps the kernel attempt in a runnable scaffold and dispatches it to a remote runtime. Without either, C08 is unrunnable for a learner who arrived at M01 from a pure ML-app background.

### C08 (path negotiation)

- **Learner blocker (verbatim):** "this is where this is getting a little ridiculous because we haven't learned the language at all. I have no idea how to run this, where to run it, what dependencies to install. You just gave me code, and you are asking me to write a harness and run it."
- **Verdict:** the curriculum failed the learner here, not the other way around. The challenge as written assumes a working Triton environment and a working knowledge of `triton.testing.do_bench`, neither of which has been built. Two acceptable paths forward, both graded:
  - **Path A (prediction-only):** the learner commits the predicted ranking and the mechanism on each side of the U in writing. Submission stops there. Partial credit on C08 (2 of 4 points) because the measurement step is skipped through no fault of the learner.
  - **Path B (scaffolded run):** the orchestrator drafts a runnable Colab notebook (kernel + harness + sweep + plot) with one-click execution on a free Colab T4 GPU. The learner clicks "Run All," pastes the resulting numbers and plot back, and writes one sentence comparing the measurements to the prediction. Full credit on C08 (4 of 4 points). The scaffolding is *delivered* to the learner, not *demanded from* them.
- **Path chosen:** Path B. Scaffold delivered as `kernel-attempt.py` in the session folder. Target runtime: Google Colab on the free-tier T4 GPU.

### C08 prediction (committed before running)

- **Ranking (verbatim):** "128, 64, 32, 256, 512, 1024."
- **Curve shape (verbatim):** "It's an inverted U."
- **Orchestrator notes:** A defensible inverted-U prediction.
  - Peak at 128 matches the canonical answer.
  - 64 placed second, 32 third: the learner is betting that "many independent block-timelines" wins even at sub-full occupancy on the left side. On the T4 the max-warps-per-SM cap is 32 (vs. A100's 64), so BLOCK=64 already saturates the warp budget while still hosting 16 blocks (max-blocks cap binds). BLOCK=32 only delivers 16 warps total (half occupancy). The 64-over-32 ordering is correct; the question is whether 32 will beat 256 in measurement. On a memory-bound vector add the right tail often degrades gently and a half-occupied left tail can lose to a moderately-loaded mid range. If the measurement shows 256 > 32, that is the trap-fall the experiment is designed to expose.
  - 256, 512, 1024 in monotonically decreasing order: matches the phase-correlation model.
- **Prediction logged. Measurement pending.**

### C08 measurement

```
BLOCK     throughput (GB/s)
--------------------------------
      32                  71.2
      64                 174.9
     128                 243.8
     256                 242.0
     512                 233.0
    1024                 229.1
```

- **Hardware:** Google Colab T4 GPU (40 SMs, max-warps-per-SM = 32, max-blocks-per-SM = 16).
- **Measured ranking:** 128 > 256 > 512 > 1024 > 64 > 32.
- **Predicted ranking:** 128 > 64 > 32 > 256 > 512 > 1024.
- **Where the prediction matched:**
  - Peak at BLOCK=128 (correct).
  - Right-side monotonic degradation (256 > 512 > 1024 in throughput) matches the phase-correlation model. The degradation is mild (~6% from peak to BLOCK=1024) because vector-add is so short that phase-correlated stalls have little room to hurt.
- **Where the prediction missed and why:**
  - BLOCK=32 came in dead last (71.2 GB/s, 29% of peak), not third. The learner predicted block-diversity would compensate for half-occupancy; the measurement shows it does not.
  - BLOCK=64 came in fifth (174.9 GB/s, 72% of peak), not second. At BLOCK=64 the T4 is at full warp occupancy *on paper* (16 blocks × 2 warps = 32 warps = the T4 cap), yet still 30% below peak.
- **The missing mechanism: launch / dispatch overhead.** Grid sizes:
  | BLOCK | blocks dispatched |
  |---|---|
  | 32 | 524,288 |
  | 64 | 262,144 |
  | 128 | 131,072 |
  | 256 | 65,536 |
  | 512 | 32,768 |
  | 1024 | 16,384 |
  At extreme small block sizes the kernel becomes dispatch-bound rather than memory-bound. The math units idle waiting for the grid scheduler to feed in the next block's warps. This is a third mechanism on the U-curve that the M01 lesson did not introduce.
- **Trap-fall logged:** the learner predicted that block-diversity (16 timelines at BLOCK=32) would beat fewer-timeline-but-full-occupancy configurations. The measurement says block-diversity alone is not enough; once dispatch overhead dominates, more blocks make the curve worse. This is the AP3-adjacent intuition from C07 firing at the opposite extreme of the curve. Resolved in-session by introducing dispatch overhead as the third mechanism.
- **Curriculum signal:** M01 lesson is missing the third mechanism. The U-curve story should be amended to include all three:
  1. **Left ramp (extreme small BLOCK):** dispatch overhead + half occupancy.
  2. **Peak:** full occupancy with low enough dispatch count.
  3. **Right tail:** phase-correlated stalls from low block-timeline count.
- **C08 grading:** full credit (4/4). The prediction was committed before running, the kernel ran correctly, the measurement is real, and the prediction-vs-measurement gap surfaced a genuine misconception that has been resolved in the post-mortem.
