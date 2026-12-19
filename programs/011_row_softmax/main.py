import cupy as cp
import numpy as np


def row_softmax(values, xp):
    """Apply softmax independently to each row of a finite float matrix."""
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("Expected a nonempty 2D matrix")
    # keepdims preserves a column per row for broadcasting.
    shifted = values - xp.max(values, axis=1, keepdims=True)
    weights = xp.exp(shifted)
    return weights / xp.sum(weights, axis=1, keepdims=True)


def check_case(values):
    result = cp.asnumpy(row_softmax(cp.asarray(values), cp))

    # Compute the CPU reference one row at a time.
    reference = []
    for row in values:
        weights = np.exp(row - np.max(row))
        reference.append(weights / weights.sum())
    np.testing.assert_allclose(
        result, np.array(reference), rtol=1e-10, atol=1e-12
    )
    assert result.shape == values.shape
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
    np.testing.assert_allclose(
        result.sum(axis=1), np.ones(values.shape[0]), rtol=1e-10
    )
    return result


def main():
    rng = np.random.default_rng(11)
    scores = rng.standard_normal((512, 1024))
    result = check_case(scores)

    # Different offsets per row must not change the probabilities.
    offsets = rng.uniform(-1000.0, 1000.0, size=(512, 1))
    shifted_result = check_case(scores + offsets)
    np.testing.assert_allclose(
        shifted_result, result, rtol=1e-10, atol=1e-12
    )

    uniform = check_case(np.zeros((3, 4)))
    np.testing.assert_allclose(uniform, np.full((3, 4), 0.25))
    single_column = check_case(np.array([[1000.0], [-1000.0]]))
    np.testing.assert_allclose(single_column, np.ones((2, 1)))

    print(f"Batch shape: {result.shape}")
    print(f"First row's first five probabilities: {result[0, :5]}")
    print(f"First five row sums: {result.sum(axis=1)[:5]}")
    print("GPU and CPU results match!")
    print("Row sums, offset invariance, uniform, and single-column checks passed!")


if __name__ == "__main__":
    main()
