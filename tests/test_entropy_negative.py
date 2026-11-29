import numpy as np
import pytest

from tsfel.feature_extraction.features import entropy
from tsfel.feature_extraction.features_utils import create_xx, gaussian, kde


def test_create_xx_negative_signal_stays_within_signal_bounds():
    signal = np.linspace(-10.0, -2.0, 20)
    xx = create_xx(signal)

    np.testing.assert_allclose(xx, np.linspace(-10.0, -2.0, 20))


@pytest.mark.parametrize("prob", ["gauss", "kde"])
def test_entropy_shift_invariant_for_negative_signals(prob):
    base = np.sin(np.linspace(0, 4 * np.pi, 100)) + 2.0  # strictly positive in [1, 3]
    neg_near = base - 10.0  # strictly negative in [-9, -7]
    neg_far = base - 100.0  # strictly negative in [-99, -97]

    expected = entropy(base, prob=prob)
    np.testing.assert_allclose(entropy(neg_near, prob=prob), expected, rtol=1e-12)
    np.testing.assert_allclose(entropy(neg_far, prob=prob), expected, rtol=1e-12)


def test_gaussian_and_kde_pdf_shift_invariant_for_negative_signals():
    base = np.linspace(1.0, 5.0, 50)
    shifted = base - 20.0

    np.testing.assert_allclose(gaussian(shifted), gaussian(base), rtol=1e-12)
    np.testing.assert_allclose(kde(shifted), kde(base), rtol=1e-12)
