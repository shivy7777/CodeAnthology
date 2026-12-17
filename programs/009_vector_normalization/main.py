import cupy as cp
import numpy as np


def normalize_gpu(vector):
    norm = cp.linalg.norm(vector)
    if norm.item() == 0.0:
        return cp.zeros_like(vector)
    return vector / norm


rng = np.random.default_rng(9)
x = rng.standard_normal(1_000_000)
x_gpu = cp.asarray(x)

gpu_result = normalize_gpu(x_gpu)
cpu_result = x / np.linalg.norm(x)

np.testing.assert_allclose(
    cp.asnumpy(gpu_result), cpu_result, rtol=1e-10, atol=1e-12
)
np.testing.assert_allclose(
    cp.linalg.norm(gpu_result).item(), 1.0, rtol=1e-10
)

# A zero vector has no unit direction; this program leaves it zero.
zero_result = normalize_gpu(cp.zeros(16, dtype=cp.float64))
np.testing.assert_array_equal(cp.asnumpy(zero_result), np.zeros(16))

print(f"Original vector length: {np.linalg.norm(x):.6f}")
print(f"Normalized GPU vector length: {cp.linalg.norm(gpu_result).item():.6f}")
print("GPU and CPU results match!")
print("Zero-vector check passed!")
