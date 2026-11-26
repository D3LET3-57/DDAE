import numpy as np

from src.metrics import (
    local_similarity,
    local_similarity_energy,
    nrmse,
    pearson_corr,
    psnr,
    snr_db,
    snr_improvement,
    ssim_section,
)


def test_snr_and_correlation():
    rng = np.random.default_rng(1)
    clean = rng.normal(size=(8, 32))
    noisy = clean + 0.5 * rng.normal(size=clean.shape)
    assert np.isfinite(snr_db(clean, noisy))
    assert snr_db(clean, clean) == float("inf")
    assert snr_improvement(clean, noisy, clean) == float("inf")
    assert abs(pearson_corr(clean, clean) - 1.0) < 1e-8


def test_image_metrics():
    rng = np.random.default_rng(2)
    clean = rng.normal(size=(16, 32))
    estimate = clean + 0.1 * rng.normal(size=clean.shape)
    assert 0.0 <= ssim_section(clean, estimate) <= 1.0
    assert np.isfinite(psnr(clean, estimate))
    assert 0.0 <= nrmse(clean, estimate) < 1.0


def test_local_similarity_range():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(16, 32))
    b = rng.normal(size=(16, 32))
    ls = local_similarity(a, b)
    assert ls.shape == a.shape
    assert np.all(ls >= -1.0) and np.all(ls <= 1.0)
    assert 0.0 <= local_similarity_energy(a, b) <= 1.0
