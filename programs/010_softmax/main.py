import cupy as cp
import numpy as np


def softmax(values, xp):
    """Compute softmax for a nonempty, finite 1D floating-point array."""
    # Subtracting the maximum prevents overflow in the exponential.
    shifted = values - xp.max(values)
    weights = xp.exp(shifted)
    return weights / xp.sum(weights)


def check_case(values):
    gpu_result = cp.asnumpy(softmax(cp.asarray(values), cp))
    cpu_result = softmax(values, np)

    np.testing.assert_allclose(
        gpu_result, cpu_result, rtol=1e-10, atol=1e-12
    )
    assert np.all(np.isfinite(gpu_result)), "Probabilities must be finite"
    assert np.all(gpu_result >= 0.0), "Probabilities must be nonnegative"
    np.testing.assert_allclose(gpu_result.sum(), 1.0, rtol=1e-10)
    return gpu_result


def main():
    rng = np.random.default_rng(10)
    logits = rng.standard_normal(1_000_000)
    result = check_case(logits)

    # These inputs would overflow if exponentiated without shifting.
    large = check_case(np.array([1000.0, 1001.0, 1002.0]))
    np.testing.assert_allclose(
        large,
        [0.09003057317038046, 0.24472847105479764, 0.6652409557748218],
        rtol=1e-10,
    )
    uniform = check_case(np.zeros(4))
    np.testing.assert_allclose(uniform, np.full(4, 0.25), rtol=1e-10)
    np.testing.assert_allclose(check_case(np.array([42.0])), [1.0])

    print(f"First five probabilities: {result[:5]}")
    print(f"Probability sum: {result.sum():.12f}")
    print(f"Large-input probabilities: {large}")
    print("GPU and CPU results match!")
    print("Large-input, uniform-input, and single-element checks passed!")


if __name__ == "__main__":
    main()
