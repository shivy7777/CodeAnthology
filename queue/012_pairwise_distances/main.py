"""Compute squared Euclidean distances by broadcasting.
Prepared with AI assistance; verify on a CUDA GPU before recording results.
"""
import numpy as np
try:
    import cupy as cp
except ImportError:
    raise SystemExit("Install a compatible CuPy build first; see the root README.")


def main():
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"CUDA initialization failed: {exc}")
    if count == 0:
        raise SystemExit("A CUDA-capable NVIDIA GPU is required.")
    rng = np.random.default_rng(42)
    a = rng.normal(size=(37, 3)).astype(np.float32)
    b = rng.normal(size=(23, 3)).astype(np.float32)
    expected = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    result = cp.sum((cp.asarray(a)[:, None, :] - cp.asarray(b)[None, :, :]) ** 2, axis=2)
    cp.cuda.Stream.null.synchronize()
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    print("PASS: GPU result matches NumPy reference.")
    print(f"Output shape: {actual.shape}; first values: {actual.ravel()[:8]}")


if __name__ == "__main__":
    main()

