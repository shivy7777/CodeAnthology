import cupy as cp
import numpy as np

rng = np.random.default_rng(8)
a = rng.random(1_000_000).astype(np.float32)
b = rng.random(1_000_000).astype(np.float32)

a_gpu = cp.asarray(a)
b_gpu = cp.asarray(b)

gpu_dot = cp.sum(a_gpu * b_gpu, dtype=cp.float64).item()
cpu_dot = np.sum(a * b, dtype=np.float64)

np.testing.assert_allclose(gpu_dot, cpu_dot, rtol=1e-10)

print(f"GPU dot product: {gpu_dot:.6f}")
print(f"CPU dot product: {cpu_dot:.6f}")
print("Results match!")
