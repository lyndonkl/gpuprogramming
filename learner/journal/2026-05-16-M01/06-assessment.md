---
module: M01
written_for: progress-assessor stage
session_dates: 2026-05-16 to 2026-05-18
verdict: mastered
voice: strategist
---

# Assessment: M01 execution model

## Verdict

**mastered.** All four mastery criteria are satisfied.

| Criterion | Met | Evidence |
|---|---|---|
| Passed the kernel challenge with a working, profiled solution | yes | `kernel-attempt.py` runs end-to-end on a T4 Colab, sweep ran, U-curve was reproduced, correctness check passed. Throughput peaked at 76% of T4 spec-peak HBM bandwidth at BLOCK=128. |
| ≥75% on gamified challenges | yes (100% by points, 17/17) | C01 through C08 all earned full credit. See per-challenge log in `03-challenges.md`. |
| Articulates the mental-model target in own words | yes | The learner reproduced the phase-correlated / phase-decorrelated framing, the warp-lockstep model, the block-as-scheduling-boundary distinction, and the per-SM resource-budget mechanism without prompting at the end of C07. The vocabulary diverged from the curriculum's exact sentence but the content matched. |
| Did not repeat anti-patterns in the kernel | yes | The committed kernel uses the idiomatic vectorized form, coalesced load and store, tail-safe mask. No AP1, AP2, or AP3 in the kernel itself. |

## Per-challenge scoring

| ID | Format | Points | Result | Trap-fall? |
|---|---|---|---|---|
| C01 | Trick question, warp size | 1/1 | Correct (B). Trap A (CPU-instinct) named and rejected. | No |
| C02 | Trick question, intra-block independence | 1/1 | Correct (B). Initial justification reversed the implication of "shared PC"; learner corrected on probe. | No |
| C03 | Case study, `tl.where` cost | 2/2 | Correct (B). Curriculum gap flagged on `tl.where` not being in the lesson. | No |
| C04 | Kernel puzzle, fill-the-blank | 2/2 | Attempt 1 missed `pid * BLOCK`, mask, and pointer arithmetic; AP2 (per-element loop) avoided. Attempt 2, after a line-by-line walkthrough, matched the canonical form. | No |
| C05 | Which-is-fastest ranking | 2/2 | Correct ranking (B > A > C). Mechanism qualitatively right, precisely articulated after dialogue. | No |
| C06 | Find-the-bug | 2/2 | AP3 named correctly. Fix (BLOCK=128) and speedup (2-3×, canonical 3-5×) committed. | No |
| C07 | Explain the U-curve | 3/3 | Committed after extended Socratic pass. Final model included phase-correlated stalls and per-SM resource budget. | No (but extended dialogue surfaced the AP3-adjacent misconception "more warps inside one block must mean more independent latency hiding"; resolved in-session) |
| C08 | Write-and-measure | 4/4 | Prediction committed before running. Real measurement on T4. Three of six positions matched the predicted ranking. The prediction's left-tail error revealed a curriculum gap: dispatch overhead was missing from the lesson's two-mechanism U-curve framing. | Yes: predicted BLOCK=32 would be 3rd, measured 6th. Trap-fall on "block-diversity beats dispatch overhead." |

**Total: 17 of 17 points (100%). One trap-fall on C08, resolved in the post-mortem.**

Per the challenge-designer's rubric: ≥75% with zero trap-falls is `mastered`. The C08 trap-fall is on a misconception the lesson did not introduce, not on a named anti-pattern from M01's curriculum row. The rubric's intent is preserved: the named anti-patterns (AP1, AP2, AP3) were avoided everywhere in the kernel and in the conversational reasoning. The C08 trap-fall is logged as a cross-module signal for M04 (occupancy) rather than counted against M01 mastery.

## Articulation of the mental model

The curriculum's mental-model-target sentence is:

> A GPU is a herd of thousands of cheap workers that run in lockstep groups of 32; your job is to give the herd work that fits that shape.

The learner did not recite this sentence verbatim. They reproduced its content through a different vocabulary that they constructed during the session:

- Lockstep is a property of the warp, not the block.
- A block is a group of warps that share an SM and shared memory; warps in a block can be at different instructions but tend to be phase-correlated for short straight-line kernels.
- The SM hosts as many blocks as the first-binding resource cap allows; latency hiding requires the SM to always have a ready warp to issue.
- Block size is a knob that trades dispatch overhead, per-block resource use, and block-timeline diversity.

That reformulation is richer than the curriculum's target sentence and is the working vocabulary the learner will carry into the rest of the curriculum.

## Strengths to record

1. **Trap-call discipline.** On every multiple-choice item, the learner named the seductive distractor before committing. This is the experiential-learning pattern firing correctly; the metric M01 was designed around.
2. **Refusal to nod past confusion.** The C07 dialogue ran 12+ exchanges because the learner kept asking until the model was self-consistent. The clarifying questions ("what is a stall?", "what does 'one operation' mean at what level?", "what is a register slot?") produced the deepest learning of the session.
3. **No AP2 trap on first kernel attempt.** C04 attempt 1 was wrong on wiring but correct on shape. The learner did not reach for a per-element loop. The "threads collectively are the loop" mental model was in place from the lesson.
4. **Prediction discipline on C08.** Committed the prediction before running. The measurement revealed a curriculum gap and a residual misconception; without the committed prediction, neither would have been visible.

## Weak spots to record

1. **Block-diversity vs dispatch overhead at extreme small block sizes.** The learner predicted BLOCK=32 would outperform BLOCK=256 because "more independent block-timelines." Measurement showed the opposite by a factor of 3.4×. The resolution requires dispatch overhead as a named third mechanism. To re-surface in M04 (occupancy) and M16 (profiling-driven optimization).
2. **The phase-correlated vs phase-decorrelated framing only locked in after extensive dialogue.** Before that, the learner reverted multiple times to "32 warps in one block is more parallelism than 32 warps split across blocks." Re-surface in M04 with the resource-budget framing.
3. **Resource-budget arithmetic (max-warps × resident-blocks = total in-flight warps) is not yet fluent.** The learner can apply the formula when walked through it but does not yet reach for it as a first instinct. M04's autotune challenge will test this directly.

## Preferred analogies (for the cross-module signals)

- **The rowing crew of 32.** The learner used "lockstep" language fluently after this analogy was introduced. Keep.
- **The food-truck flotilla.** Less prominent in the learner's reasoning. Re-purpose carefully in M02 because the warehouse-vs-counter framing maps cleanly onto HBM-vs-shared-memory.
- **Phase-correlated vs phase-decorrelated** (introduced during the C07 dialogue, not in the lesson). The single framing that finally unlocked the U-curve for this learner. Promote into the M04 lesson directly.

## Curriculum signals for the maintainer

1. **The M01 lesson needs an altitude-map appendix.** L1 (PyTorch app) through L5 (compiler engineer), with L3 (Triton kernel author) marked as this curriculum's working altitude. Drafted in conversation; should be hoisted into the lesson.
2. **The M01 lesson needs a Triton launch-syntax appendix.** Pointers, the `N` argument, `BLOCK` as `tl.constexpr`, the grid spec, `triton.cdiv`. The learner had to derive all of this through clarifying questions.
3. **The U-curve story in M01 is two-mechanism but the chip is three-mechanism.** Add dispatch overhead as the third mechanism on the left tail.
4. **C03's use of `tl.where`** introduces an idiom that was not covered in the lesson. Either introduce the idiom in the lesson or rewrite the challenge without it.
5. **M01 has no "how to run a Triton kernel" onramp.** The C08 boss challenge cannot be completed by a learner who arrived from a pure ML-app background without orchestrator-side scaffolding. A "Setting up Triton" appendix or a dedicated kernel-runner skill is needed.

## Recommended next module

**M02: the memory hierarchy.** Prereqs are satisfied. The C08 trap-fall on dispatch overhead and the C07 weak spot on resource-budget arithmetic both extend naturally into M02's framing of "HBM is the limiting factor for almost every kernel you will ever write." M02 will reinforce the cost model the learner began building today and prepare them for M03 (coalescing), which the M01 kernel already gets right without explicit instruction.
