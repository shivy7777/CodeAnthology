import numpy as np
import cupy as cp


def main():
    rng = np.random.default_rng(42)
    x = rng.random(100_000, dtype=np.float32)
    y = rng.random(100_000, dtype=np.float32)
    alpha = np.float32(2.5)

    x_gpu = cp.asarray(x)
    y_gpu = cp.asarray(y)
    result_gpu = alpha * x_gpu + y_gpu

    result = cp.asnumpy(result_gpu)
    expected = alpha * x + y

    np.testing.assert_allclose(result, expected, rtol=1e-6)

    print("GPU SAXPY matches NumPy.")
    print("First five results:", result[:5])


if __name__ == "__main__":
    main()
