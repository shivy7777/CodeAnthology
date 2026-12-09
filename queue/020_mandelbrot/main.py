"""Compute escape counts with a custom per-pixel CUDA kernel.
Prepared with AI assistance; verify on a CUDA GPU before recording results.
"""
import numpy as np
try:
    import cupy as cp
except ImportError:
    raise SystemExit("Install a compatible CuPy build first; see the root README.")

def mandelbrot_gpu(xs, ys):
    kernel = cp.RawKernel(r'''
    extern "C" __global__ void mandel(const float* xs, const float* ys,
                                     int* out, int width, int height) {
        int i = blockDim.x * blockIdx.x + threadIdx.x;
        if (i >= width * height) return;
        double cr = xs[i % width], ci = ys[i / width];
        double zr = 0, zi = 0;
        int count = 0;
        while (zr*zr + zi*zi <= 4.0 && count < 80) {
            double next = zr*zr - zi*zi + cr;
            zi = 2.0*zr*zi + ci;
            zr = next;
            ++count;
        }
        out[i] = count;
    }
    ''', "mandel", options=("--fmad=false",))
    out = cp.empty((ys.size, xs.size), dtype=cp.int32)
    kernel(((out.size + 255)//256,), (256,),
           (cp.asarray(xs), cp.asarray(ys), out, np.int32(xs.size), np.int32(ys.size)))
    return out


def mandelbrot_cpu(xs, ys):
    out = np.empty((ys.size, xs.size), dtype=np.int32)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            zr = zi = 0.0
            count = 0
            while zr*zr + zi*zi <= 4.0 and count < 80:
                nxt = zr*zr - zi*zi + float(x)
                zi = 2.0*zr*zi + float(y)
                zr = nxt
                count += 1
            out[row, col] = count
    return out

def main():
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"CUDA initialization failed: {exc}")
    if count == 0:
        raise SystemExit("A CUDA-capable NVIDIA GPU is required.")
    rng = np.random.default_rng(42)
    a = np.linspace(-2, 1, 97, dtype=np.float32)
    b = np.linspace(-1, 1, 65, dtype=np.float32)
    expected = mandelbrot_cpu(a, b)
    result = mandelbrot_gpu(a, b)
    cp.cuda.Stream.null.synchronize()
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    print("PASS: GPU result matches NumPy reference.")
    print(f"Output shape: {actual.shape}; first values: {actual.ravel()[:8]}")


if __name__ == "__main__":
    main()

