# CodeAnthology

I'm learning CUDA with the goal of mastering it for GPU engineering.

## GPU matrix multiplication

A Python program that multiplies two matrices on an NVIDIA GPU using CuPy and checks the result against NumPy.

With Python 3.11–3.12 and a compatible CUDA 12.x environment:

```text
python -m pip install -r requirements-cuda12.txt
python programs/001_gpu_matrix_multiplication/main.py
```

Requires an NVIDIA GPU and a compatible driver. GPU execution has not been verified yet.
