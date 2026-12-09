"""Remove high-frequency noise in the frequency domain.
Prepared with AI assistance; verify on a CUDA GPU before recording results.
"""
import numpy as np
try:
    import cupy as cp
except ImportError:
    raise SystemExit("Install a compatible CuPy build first; see the root README.")

def filter_signal(x, xp):
    spectrum = xp.fft.rfft(x)
    spectrum[xp.fft.rfftfreq(x.size, d=1/1024) > 50] = 0
    return xp.fft.irfft(spectrum, n=x.size)

def main():
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise SystemExit(f"CUDA initialization failed: {exc}")
    if count == 0:
        raise SystemExit("A CUDA-capable NVIDIA GPU is required.")
    rng = np.random.default_rng(42)
    t = np.arange(1024, dtype=np.float64) / 1024
    a = np.sin(2*np.pi*10*t) + 0.25*np.sin(2*np.pi*200*t)
    expected = filter_signal(a, np)
    result = filter_signal(cp.asarray(a), cp)
    cp.cuda.Stream.null.synchronize()
    actual = cp.asnumpy(result)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    print("PASS: GPU result matches NumPy reference.")
    print(f"Output shape: {actual.shape}; first values: {actual.ravel()[:8]}")


if __name__ == "__main__":
    main()

