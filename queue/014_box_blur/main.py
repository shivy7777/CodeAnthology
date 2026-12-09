"""Blur a synthetic image using a zero-padded 3x3 stencil.
Prepared with AI assistance; verify on a CUDA GPU before recording results.
"""
import numpy as np
try:
    import cupy as cp
except ImportError:
    raise SystemExit("Install a compatible CuPy build first; see the root README.")

def blur(x, xp):
    padded = xp.pad(x, 1, mode="constant")
    out = xp.zeros_like(x)
    for dy in range(3):
        for dx in range(3):
            out += padded[dy:dy+x.shape[0], dx:dx+x.shape[1]]
    return out / 9

def main():
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"CUDA initialization failed: {exc}")
    if count == 0:
        raise SystemExit("A CUDA-capable NVIDIA GPU is required.")
    rng = np.random.default_rng(42)
    a = rng.random((65, 97)).astype(np.float32)
    expected = blur(a, np)
    result = blur(cp.asarray(a), cp)
    cp.cuda.Stream.null.synchronize()
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    print("PASS: GPU result matches NumPy reference.")
    print(f"Output shape: {actual.shape}; first values: {actual.ravel()[:8]}")


if __name__ == "__main__":
    main()

