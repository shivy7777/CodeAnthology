import cupy as cp
import numpy as np

rng = np.random.default_rng(85)
a = rng.standard_normal(1_000_000)
b = rng.standard_normal(1_000_000)

a_gpu = cp.asarray(a)
b_gpu = cp.asarray(b)

gpu_similarity = (
    cp.dot(a_gpu, b_gpu)
    / (cp.linalg.norm(a_gpu) * cp.linalg.norm(b_gpu))
).item()

cpu_similarity = (
    np.dot(a, b)
    / (np.linalg.norm(a) * np.linalg.norm(b))
)

np.testing.assert_allclose(
    gpu_similarity, cpu_similarity, rtol=1e-8, atol=1e-12
)

print(f"GPU cosine similarity: {gpu_similarity:.8f}")
print(f"CPU cosine similarity: {cpu_similarity:.8f}")
print("Results match!")
