import numpy as np
import cupy as cp


def main():
    rng = np.random.default_rng(42)
    matrix = rng.random((128, 256), dtype=np.float32)

    matrix_gpu = cp.asarray(matrix)
    result_gpu = cp.ascontiguousarray(matrix_gpu.T)

    result = cp.asnumpy(result_gpu)
    expected = matrix.T

    np.testing.assert_array_equal(result, expected)

    print("GPU matrix transpose matches NumPy.")
    print("Original shape:", matrix.shape)
    print("Transposed shape:", result.shape)
    print("First five values of row 0:", result[0, :5])


if __name__ == "__main__":
    main()
