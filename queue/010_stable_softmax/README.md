# Day 10: stable softmax

Normalize rows while avoiding overflow.

Run from this directory with `python main.py` after following the root installation instructions. Uses small, deterministic inputs and checks the GPU output against a NumPy reference. CUDA device execution has not been verified during preparation.

Learning exercise: Explain why subtracting each row maximum preserves probabilities.


