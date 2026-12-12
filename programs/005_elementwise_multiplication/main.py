import numpy as np
import cupy as cp


def main():
    rng = np.random.default_rng(42)
    a = rng.random(100_000, dtype=np.float32)
    b = rng.random(100_000, dtype=np.float32)

    a_gpu = cp.asarray(a)
    b_gpu = cp.asarray(b)
    result_gpu = a_gpu * b_gpu

    result = cp.asnumpy(result_gpu)
    expected = a * b

    np.testing.assert_allclose(result, expected, rtol=1e-6)

    print("GPU elementwise multiplication matches NumPy.")
    print("First five results:", result[:5])


if __name__ == "__main__":
    main()
