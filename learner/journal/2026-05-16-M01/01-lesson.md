---
module: M01
written_for: intuition stage
mental_model_target: A GPU is a herd of thousands of cheap workers that run in lockstep groups of 32; your job is to give the herd work that fits that shape.
analogies_used: [rowing-crew-of-thirty-two, fleet-of-identical-food-trucks]
voice: strategist
---

# M01: The execution model

## The picture

The first GPU kernel almost everyone writes is a vector add. Take a million floats and add 1.0 to each. The CPU version is a single loop, one worker, a million iterations, milliseconds of work. The naïve transition to a GPU is to assume the speedup tracks the hardware's worker count: ~10,000 workers, ~10,000× faster. That assumption is wrong by an order of magnitude, in a direction the CPU model cannot predict, and the reason is structural rather than incidental. The whole of this module sits inside that gap.

The implicit question the learner is trying to answer:

> Given thousands of workers, what *shape* of work do they need?

On a CPU the answer is "split the array N ways and forget about it." The GPU answer is far more constrained, and the constraint is what the next two analogies make visible.

---

## Analogy 1: The rowing crew of thirty-two

Picture a long narrow rowing shell with 32 rowers inside it. The boat moves only when every rower pulls on the same beat. A coxswain at the stern shouts "stroke" and at that instant all 32 oars enter the water together; at the next call they all leave together. The speed of the boat is set by the speed of the shared beat, because all 32 are synchronized to it.

Now suppose 24 of the rowers need a normal stroke and 8 need a turning correction. The boat cannot run two strokes at the same time. The coxswain calls the normal stroke; the 8 correction rowers sit out and idle. The coxswain then calls the correction stroke; the 24 normal rowers sit out and idle. The boat used two beats to do what one should have done.

That idle-then-do-the-other-half pattern is **warp divergence**, and it is the single most common surprise for an engineer arriving on a GPU. The number 32 is not arbitrary and not configurable. It is the size of the boat, and the boat is the unit of execution. Inside the boat every rower runs the same instruction on the same beat.

**Where the analogy stops.** A real rower can choose to stop rowing; a GPU thread in a warp cannot. The hardware enforces the lockstep with a per-lane mask that idles the inactive threads. A real boat also has differentiated roles (stroke seat, bowman); inside a warp every lane is identical silicon executing identical code, distinguished only by thread index. The analogy is excellent on lockstep, looser on agency, and silent on the cost of swapping warps in and out (which M02 will cover).

---

## Analogy 2: A fleet of identical food trucks at a festival

Zoom out from one boat to the whole flotilla. A music festival has 50,000 hungry attendees. The operator does not deploy one giant cafeteria; the operator deploys 100 identical food trucks. Each truck makes the same menu. Each truck has a fixed-size crew of perhaps eight cooks. Each truck has its own counter where ingredients sit during the lunch rush. Trucks do not hand ingredients to each other directly; if Truck #7 wants something Truck #12 has, the answer is to drive back to the warehouse and pick it up again.

This is the **grid of blocks**:

- The festival is the whole computation.
- Each food truck is one **program** in Triton's vocabulary, equivalently one **thread block** in CUDA's.
- The cooks inside a truck are the **threads** in a block, organized internally as one or more 32-rower **warps** (the rowing crews from Analogy 1).
- The truck's counter is **shared memory** (small, fast, on-chip per block).
- The far warehouse is **HBM**, the GPU's main memory (large, slow, off-chip).

Every truck runs the exact same recipe. The only thing different between trucks #7 and #12 is their *index*: Truck #7 serves customers 700-799, Truck #12 serves customers 1200-1299. Same program, different range of work, no shared state.

**Where the analogy stops.** Real food trucks chat on the radio; GPU blocks essentially cannot. Cross-block coordination is only possible through HBM, the slow warehouse round-trip, which is roughly the most expensive thing a kernel can do. The analogy captures independence and replication well; it dangerously understates how expensive cross-block coordination is. M02 will make the warehouse cost concrete.

---

## Building the idea ourselves

The questions below are designed to be guessed at before being answered. Falling for the obvious-but-wrong response on questions 4 and 5 is the highest-signal moment in this section.

1. **Q:** Launching 1,000,000 GPU threads to add 1.0 to a 1,000,000-element vector, one thread per element. Does the GPU spin up 1,000,000 physical workers simultaneously?
   **A:** No. The launcher creates programs (blocks). Each block contains some number of threads (often 128). The GPU runs as many blocks as fit on the chip's physical lanes (the streaming multiprocessors, or SMs) and queues the rest. A million threads almost always means thousands of blocks streaming through hundreds of physical lanes.

2. **Q:** Inside one block of 128 threads, do those 128 threads run independently of one another?
   **A:** No. They are grouped into chunks of 32, called warps. The 32 threads in a warp execute the same instruction in the same cycle. Different warps within the same block can be at different instructions; threads within one warp cannot.

3. **Q:** What is special about the number 32?
   **A:** It is the hardware-fixed warp size on NVIDIA GPUs. It is not a tuning knob. The memory subsystem, the dispatch logic, and the warp scheduler are all built around 32-wide groups. A 30-thread block still launches a warp of 32 with 2 lanes masked off; a 33-thread block launches two warps, the second with 31 lanes masked off.

4. **Q:** What happens when the code says `if (thread_id % 2 == 0) do_A() else do_B()` inside a warp that contains both even and odd threads?
   **A:** The warp executes `do_A()` with the odd lanes masked off (idle), then executes `do_B()` with the even lanes masked off (idle). Both branches run serially inside the warp. This is warp divergence: the rowing crew running both strokes one after the other.

5. **Q:** If "more threads equals more parallelism," what stops the engineer from always asking for the maximum?
   **A:** Each thread costs registers (a fixed on-chip pool per SM) and the block shares a fixed shared-memory pool. A bigger block claims more of each, which lowers the count of blocks that can live on the SM at once. Past a sweet spot, adding threads makes the kernel wait *more*, not less, because the SM can no longer hide memory latency by swapping to a sibling block. The optimum is rarely the largest legal block.

6. **Q:** The CPU model is "one worker, N tickets, serial." State the GPU model in one sentence.
   **A:** A herd of thousands of cheap workers that run in lockstep groups of 32, organized into independent blocks of a few warps each, sharing on-chip scratch space within a block. The shape of the work determines the performance.

By the end the learner should be able to state:

> A GPU is a herd of thousands of cheap workers that run in lockstep groups of 32; your job is to give the herd work that fits that shape.

---

## Worked example: a 32-element vector add, byte by byte

Take a 32-element float32 array `x[0..31]` and compute `y[i] = x[i] + 1.0`. Use exactly one block of 32 threads, which is exactly one warp.

```python
@triton.jit
def add_one(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid     = tl.program_id(0)            # which block am I? (here, 0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)  # [0, 1, 2, ..., 31]
    mask    = offsets < N                 # all True for N=32
    x       = tl.load(X_ptr + offsets, mask=mask)
    y       = x + 1.0
    tl.store(Y_ptr + offsets, y, mask=mask)
```

The physical sequence of events:

| Beat | What the warp does | What each of the 32 threads sees |
|---|---|---|
| 1 | `pid = 0` | All 32 threads compute the same `pid = 0`. |
| 2 | `offsets = arange(0,32)` | Lane `i` ends up with `offsets = i`. The vector expression produces 32 distinct values in one instruction. |
| 3 | `mask < 32` | All 32 lanes compute `True`. One instruction. |
| 4 | `tl.load(...)` | 32 contiguous float32 reads. Bytes 0-127 are read in a single 128-byte transaction (one cache line). This is **coalesced** access, the focus of M03. |
| 5 | `x + 1.0` | 32 adds in one instruction. |
| 6 | `tl.store(...)` | 32 contiguous writes in one transaction. |

The 32-element kernel runs in roughly six warp-instructions plus the memory wait. No thread is "looping" over its element. The threads collectively *are* the loop. The vectorization is structural, not syntactic.

The wrong-but-plausible alternative makes the lesson visible. Imagine writing `for i in range(32): y[i] = x[i] + 1.0` inside the kernel and launching one thread. The result is identical and correct. The performance is roughly 32× worse, because 31 lanes of the warp sit idle while one thread loops. Same workload, same answer, wrong shape.

The shape of the work is the performance.

---

## The mental model in one sentence

> A GPU is a herd of thousands of cheap workers that run in lockstep groups of 32; your job is to give the herd work that fits that shape.

---

## What to carry into the next stage

- **32 is hardware, not configurable.** It is the granularity at which the GPU schedules.
- **Threads in a warp lack independent control flow.** They share one program counter and one instruction stream.
- **Blocks (Triton "programs") are independent**; they run the same code and differ only by `program_id`.
- **Total thread count is the wrong question.** The right question is how many blocks fit concurrently on one SM, and that count is set by per-block resource use rather than by the thread number requested.
