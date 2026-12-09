# Day 13: monte carlo pi

Estimate pi using identical CPU and GPU samples.

Run from this directory with `python main.py` after following the root installation instructions. Uses small, deterministic inputs and checks the GPU output against a NumPy reference. CUDA device execution has not been verified during preparation.

Learning exercise: Generate samples on the GPU and examine statistical error.

The CPU comparison validates the computation on the same samples, not the statistical accuracy of pi.

