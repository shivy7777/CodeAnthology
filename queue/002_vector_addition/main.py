"""Write a bounds-checked CUDA kernel and launch threads from Python.
Prepared with AI assistance; verify on a CUDA GPU before recording results.
"""
import numpy as np
try:
    import cupy as cp
except ImportError:
    raise SystemExit("Install a compatible CuPy build first; see the root README.")

def raw_add(a, b):
    kernel = cp.RawKernel(r'''
    extern "C" __global__ void add(const float* a, const float* b, float* out, int n) {
        int i = blockDim.x * blockIdx.x + threadIdx.x;
        if (i < n) out[i] = a[i] + b[i];
    }
    ''', "add")
    x, y = cp.asarray(a), cp.asarray(b)
    out = cp.empty_like(x)
    kernel(((a.size + 255) // 256,), (256,), (x, y, out, np.int32(a.size)))
    return out

def main():
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"CUDA initialization failed: {exc}")
    if count == 0:
        raise SystemExit("A CUDA-capable NVIDIA GPU is required.")
    rng = np.random.default_rng(42)
    a = rng.normal(size=1003).astype(np.float32)
    b = rng.normal(size=1003).astype(np.float32)
    expected = a + b
    result = raw_add(a, b)
    cp.cuda.Stream.null.synchronize()
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    print("PASS: GPU result matches NumPy reference.")
    print(f"Output shape: {actual.shape}; first values: {actual.ravel()[:8]}")


if __name__ == "__main__":
    main()

