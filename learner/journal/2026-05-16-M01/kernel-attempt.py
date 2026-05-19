# M01 C08: write-and-measure the vector-add U-curve.
#
# Drop this entire file into a single Google Colab cell.
# Setup before running:
#   1. Open https://colab.research.google.com/ and create a new notebook.
#   2. Runtime → Change runtime type → T4 GPU (free tier). Save.
#   3. Paste this file into the first cell.
#   4. Runtime → Run all.
# The cell prints a throughput table and renders a plot of the U-curve.
# Paste the printed table and the plot back to the orchestrator.

import torch
import triton
import triton.language as tl
import matplotlib.pyplot as plt

assert torch.cuda.is_available(), "No CUDA device visible. Set Runtime to GPU in Colab."


# The kernel: the idiomatic vector-add form developed across C04.
# One thread per element. Coalesced load, coalesced store, tail-safe mask.
@triton.jit
def add_one(X_ptr, Y_ptr, N, BLOCK: tl.constexpr):
    pid     = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask    = offsets < N
    x       = tl.load(X_ptr + offsets, mask=mask)
    tl.store(Y_ptr + offsets, x + 1.0, mask=mask)


def run_one_block_size(N: int, BLOCK: int) -> float:
    """Return measured throughput in GB/s for the given block size."""
    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    grid = (triton.cdiv(N, BLOCK),)

    def launch():
        add_one[grid](x, y, N, BLOCK=BLOCK)

    # do_bench warms up, runs many iterations, returns median milliseconds.
    ms = triton.testing.do_bench(launch, warmup=25, rep=200)

    # 4 bytes per float32; one read of x, one write of y per element.
    bytes_moved = 2 * N * 4
    gb_per_s = (bytes_moved / 1e9) / (ms / 1e3)
    return gb_per_s


N = 16 * 1024 * 1024  # 16M float32 elements
block_sizes = [32, 64, 128, 256, 512, 1024]

print(f"{'BLOCK':>8}  {'throughput (GB/s)':>20}")
print("-" * 32)
results = []
for B in block_sizes:
    gbps = run_one_block_size(N, B)
    results.append((B, gbps))
    print(f"{B:>8}  {gbps:>20.1f}")

# Plot the U-curve (memory-bound vector add: the right side is gentler than for
# kernels that allocate shared memory, but the shape is the same).
xs = [b for b, _ in results]
ys = [g for _, g in results]
plt.figure(figsize=(7, 4))
plt.plot(xs, ys, marker="o")
plt.xscale("log", base=2)
plt.xlabel("BLOCK size (threads per block, log scale)")
plt.ylabel("Throughput (GB/s)")
plt.title("M01 C08: vector-add throughput vs block size")
plt.grid(True, which="both", alpha=0.3)
plt.show()

# Sanity check the kernel correctness on the last configuration.
x_check = torch.randn(1024, device="cuda", dtype=torch.float32)
y_check = torch.empty_like(x_check)
add_one[(triton.cdiv(1024, 128),)](x_check, y_check, 1024, BLOCK=128)
torch.testing.assert_close(y_check, x_check + 1.0)
print("\ncorrectness check: PASS")
