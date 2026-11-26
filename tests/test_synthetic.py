import numpy as np

from src.data import snr_db
from src.synthetic import generate_linear_events, make_synthetic_dataset


def test_generated_shapes_and_snr():
    clean, noisy, snrs = make_synthetic_dataset(
        n_models=3, n_traces=8, n_samples=128, snr_min=-5.0, snr_max=-5.0, seed=0
    )
    assert clean.shape == (3, 8, 128)
    assert noisy.shape == clean.shape
    assert snrs.shape == (3,)
    for i in range(3):
        measured = snr_db(clean[i], noisy[i])
        assert abs(measured - (-5.0)) < 0.5


def test_linear_events_are_finite():
    section = generate_linear_events(n_traces=16, n_samples=256, seed=1)
    assert section.shape == (16, 256)
    assert np.isfinite(section).all()
    assert np.max(np.abs(section)) <= 1.0 + 1e-6
