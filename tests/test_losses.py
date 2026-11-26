import numpy as np
import tensorflow as tf

from src.losses import (
    mse_loss,
    notebook_corr_loss,
    paper_corr_loss,
    paper_corr_loss_sq,
    pearson_corr_tf,
)


def test_mse_identity_is_zero():
    x = tf.constant(np.random.default_rng(0).normal(size=(4, 8)), dtype=tf.float32)
    assert float(mse_loss(x, x)) == 0.0


def test_corr_losses_identity_are_zero():
    x = tf.constant(np.random.default_rng(1).normal(size=(4, 8)), dtype=tf.float32)
    assert abs(float(paper_corr_loss(x, x))) < 1e-6
    assert abs(float(paper_corr_loss_sq(x, x))) < 1e-6
    assert abs(float(notebook_corr_loss(x, x))) < 1e-6


def test_pearson_range():
    rng = np.random.default_rng(2)
    a = tf.constant(rng.normal(size=(16, 32)), dtype=tf.float32)
    b = tf.constant(rng.normal(size=(16, 32)), dtype=tf.float32)
    r = float(pearson_corr_tf(a, b))
    assert -1.0 <= r <= 1.0
