"""Compute softened gravitational acceleration without self-force.
Prepared with AI assistance; verify on a CUDA GPU before recording results.
"""
import numpy as np
try:
    import cupy as cp
except ImportError:
    raise SystemExit("Install a compatible CuPy build first; see the root README.")

def gravity(x, xp):
    delta = x[None, :, :] - x[:, None, :]
    squared = xp.sum(delta * delta, axis=2) + 0.01
    weights = squared ** (-1.5)
    xp.fill_diagonal(weights, 0)
    return xp.sum(delta * weights[:, :, None], axis=1)

def main():
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"CUDA initialization failed: {exc}")
    if count == 0:
        raise SystemExit("A CUDA-capable NVIDIA GPU is required.")
    rng = np.random.default_rng(42)
    a = rng.normal(size=(127, 3)).astype(np.float32)
    expected = gravity(a, np)
    result = gravity(cp.asarray(a), cp)
    cp.cuda.Stream.null.synchronize()
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    print("PASS: GPU result matches NumPy reference.")
    print(f"Output shape: {actual.shape}; first values: {actual.ravel()[:8]}")


if __name__ == "__main__":
    main()

