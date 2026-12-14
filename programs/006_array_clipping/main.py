import numpy as np
import cupy as cp


def main():
    rng = np.random.default_rng(42)
    values = rng.uniform(-10, 10, size=100_000).astype(np.float32)
    lower = np.float32(-2)
    upper = np.float32(2)

    values_gpu = cp.asarray(values)
    result_gpu = cp.clip(values_gpu, lower, upper)

    result = cp.asnumpy(result_gpu)
    expected = np.clip(values, lower, upper)

    np.testing.assert_array_equal(result, expected)

    print("GPU array clipping matches NumPy.")
    print("Before:", values[:5])
    print("After:", result[:5])


if __name__ == "__main__":
    main()
