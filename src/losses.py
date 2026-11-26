from __future__ import annotations

import tensorflow as tf


def _flatten(x: tf.Tensor) -> tf.Tensor:
    return tf.reshape(x, [-1])


def pearson_corr_tf(a: tf.Tensor, b: tf.Tensor, eps: float = 1e-8) -> tf.Tensor:
    a = _flatten(a)
    b = _flatten(b)
    a = a - tf.reduce_mean(a)
    b = b - tf.reduce_mean(b)
    num = tf.reduce_sum(a * b)
    den = tf.sqrt(tf.reduce_sum(a * a) * tf.reduce_sum(b * b)) + eps
    return num / den


def mse_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.square(y_true - y_pred))


def paper_corr_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return pearson_corr_tf(y_true - y_pred, y_pred)


def paper_corr_loss_sq(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.square(pearson_corr_tf(y_true - y_pred, y_pred))


def notebook_corr_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    corr1: float = 0.0,
    corr2: float = 1.0,
) -> tf.Tensor:
    r_residual = pearson_corr_tf(y_true - y_pred, y_pred)
    r_input = pearson_corr_tf(y_true, y_pred)
    return tf.square(corr1 - r_residual) + tf.square(corr2 - r_input)


def make_regularized_loss(
    pretrained_model=None,
    corr1: float = 0.0,
    corr2: float = 1.0,
    lambda_e: float = 0.1,
    lambda_a: float = 0.0,
    alpha: float = 0.5,
    eps: float = 1e-8,
):
    def loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        r_residual = pearson_corr_tf(y_true - y_pred, y_pred, eps=eps)
        r_input = pearson_corr_tf(y_true, y_pred, eps=eps)
        base = tf.square(corr1 - r_residual) + tf.square(corr2 - r_input)
        energy = tf.reduce_mean(tf.square(y_pred)) / (
            tf.reduce_mean(tf.square(y_true)) + eps
        )
        total = base + lambda_e * tf.square(energy - alpha)
        if pretrained_model is not None and lambda_a > 0.0:
            anchor = pretrained_model(y_true, training=False)
            total = total + lambda_a * tf.reduce_mean(tf.square(y_pred - anchor))
        return total

    return loss
