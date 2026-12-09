# Day 20: mandelbrot

Compute escape counts with a custom per-pixel CUDA kernel.

Run from this directory with `python main.py` after following the root installation instructions. Uses small, deterministic inputs and checks the GPU output against a NumPy reference. CUDA device execution has not been verified during preparation.

Learning exercise: Render the counts as an image and vary maximum iterations.

Both implementations use double-precision iterations and identical float32 coordinates. Disabling fused multiply-add reduces boundary discrepancies; chaotic boundary pixels can still be sensitive to floating-point differences.

