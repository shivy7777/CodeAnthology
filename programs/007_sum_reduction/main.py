import cupy as cp
import numpy as np

rng = np.random.default_rng(7)
x = rng.random(1_000_000).astype(np.float32)

x_gpu = cp.asarray(x)
gpu_sum = cp.sum(x_gpu, dtype=cp.float64).item()
cpu_sum = np.sum(x, dtype=np.float64)

np.testing.assert_allclose(gpu_sum, cpu_sum, rtol=1e-10)

print(f"GPU sum: {gpu_sum:.6f}")
print(f"CPU sum: {cpu_sum:.6f}")
print("Results match!")
