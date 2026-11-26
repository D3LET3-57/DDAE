from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from src.data import add_gaussian_noise, load_ddae_syn, load_field, split_traces
from src.losses import (
    make_regularized_loss,
    mse_loss,
    notebook_corr_loss,
    paper_corr_loss,
    paper_corr_loss_sq,
)
from src.metrics import evaluate_denoising
from src.models import build_ddae, count_params, transfer_weights
from src.window import extract_windows, overlap_add


class ThresholdStopping(keras.callbacks.Callback):
    def __init__(self, threshold: float, monitor: str = "loss", absolute: bool = False):
        super().__init__()
        self.threshold = float(threshold)
        self.monitor = monitor
        self.absolute = absolute
        self.stopped_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        value = logs.get(self.monitor)
        if value is None:
            return
        value = abs(float(value)) if self.absolute else float(value)
        if value < self.threshold:
            self.stopped_epoch = epoch
            self.model.stop_training = True


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def configure_gpu() -> None:
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def load_config(path: str | Path) -> dict:
    with open(path, "r") as handle:
        config = yaml.safe_load(handle)
    if config is None:
        raise ValueError(f"empty config: {path}")
    return config


def resolve_loss(name: str, config: dict, pretrained_model=None):
    if name == "mse":
        return mse_loss
    if name == "paper_corr":
        return paper_corr_loss
    if name == "paper_corr_sq":
        return paper_corr_loss_sq
    if name == "notebook_corr":
        return notebook_corr_loss
    if name == "regularized":
        return make_regularized_loss(
            pretrained_model=pretrained_model,
            corr1=float(config.get("corr1", 0.0)),
            corr2=float(config.get("corr2", 1.0)),
            lambda_e=float(config.get("lambda_e", 0.1)),
            lambda_a=float(config.get("lambda_a", 0.0)),
            alpha=float(config.get("alpha", 0.5)),
        )
    raise ValueError(f"unknown loss: {name}")


def prepare_windows(data: np.ndarray, config: dict):
    return extract_windows(
        data,
        config["window_size"],
        mode=config["window_mode"],
        hop=config.get("hop"),
    )


def split_dataset(config: dict):
    dataset = config["dataset"]
    seed = int(config.get("seed", 42))
    val_frac = float(config.get("val_frac", 0.0))
    test_frac = float(config.get("test_frac", 0.0))

    if dataset == "synthetic":
        clean, noisy = load_ddae_syn(config["data_path"])
        clean_train, clean_val, clean_test = split_traces(
            clean, val_frac, test_frac, seed
        )
        noisy_train, noisy_val, noisy_test = split_traces(
            noisy, val_frac, test_frac, seed
        )
        return {
            "x_train": noisy_train,
            "y_train": clean_train,
            "x_val": noisy_val,
            "y_val": clean_val,
            "x_test": noisy_test,
            "y_test": clean_test,
            "clean_test": clean_test,
            "noisy_test": noisy_test,
            "is_synthetic": True,
        }

    if dataset == "synthetic_generated":
        from src.synthetic import make_synthetic_dataset

        clean_models, noisy_models, snrs = make_synthetic_dataset(
            n_models=int(config.get("n_models", 100)),
            n_traces=int(config.get("n_traces", 48)),
            n_samples=int(config.get("n_samples", 496)),
            snr_min=float(config.get("snr_min", -20.0)),
            snr_max=float(config.get("snr_max", 20.0)),
            seed=seed,
        )
        n_models = clean_models.shape[0]
        n_samples = clean_models.shape[-1]
        n_train = int(round(n_models * float(config.get("train_frac", 0.7))))
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n_models)
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]
        clean_train = clean_models[train_idx].reshape(-1, n_samples)
        noisy_train = noisy_models[train_idx].reshape(-1, n_samples)
        clean_test = clean_models[test_idx].reshape(-1, n_samples)
        noisy_test = noisy_models[test_idx].reshape(-1, n_samples)
        empty = np.empty((0, n_samples), dtype=np.float32)
        return {
            "x_train": noisy_train,
            "y_train": clean_train,
            "x_val": empty,
            "y_val": empty,
            "x_test": noisy_test,
            "y_test": clean_test,
            "clean_test": clean_test,
            "noisy_test": noisy_test,
            "is_synthetic": True,
            "snrs_test": snrs[test_idx],
        }

    if dataset == "field":
        field = load_field(config["data_path"])
        data = field["dn1"]
        train, val, test = split_traces(data, val_frac, test_frac, seed)
        return {
            "x_train": train,
            "y_train": train,
            "x_val": val,
            "y_val": val,
            "x_test": test,
            "y_test": test,
            "clean_test": None,
            "noisy_test": test,
            "is_synthetic": False,
            "field": field,
        }

    if dataset == "npy_field":
        array = np.load(config["data_path"]).astype(np.float32)
        original_shape = tuple(array.shape)
        if array.ndim == 3:
            flat = array.reshape(-1, array.shape[-1])
        elif array.ndim == 2:
            flat = array
        else:
            raise ValueError("npy_field expects a 2D or 3D array")
        noise_snr = config.get("noise_snr_db")
        if noise_snr is not None:
            clean = flat
            noisy = add_gaussian_noise(flat, float(noise_snr), seed=seed)
            has_clean = True
        else:
            clean = None
            noisy = flat
            has_clean = False
        clean_train, clean_val, clean_test = split_traces(
            clean if clean is not None else noisy, val_frac, test_frac, seed
        )
        noisy_train, noisy_val, noisy_test = split_traces(
            noisy, val_frac, test_frac, seed
        )
        return {
            "x_train": noisy_train,
            "y_train": clean_train if has_clean else noisy_train,
            "x_val": noisy_val,
            "y_val": clean_val if has_clean else noisy_val,
            "x_test": noisy_test,
            "y_test": clean_test if has_clean else noisy_test,
            "clean_test": clean_test if has_clean else None,
            "noisy_test": noisy_test,
            "is_synthetic": has_clean,
            "original_shape": original_shape,
            "noise_snr_db": noise_snr,
        }

    raise ValueError(f"unknown dataset: {dataset}")


def train(config: dict) -> dict:
    set_seed(int(config.get("seed", 42)))
    configure_gpu()

    experiment = config["experiment"]
    results_dir = Path(config.get("results_dir", "results"))
    weights_dir = results_dir / "weights"
    metrics_dir = results_dir / "metrics"
    predictions_dir = results_dir / "predictions"
    for path in (weights_dir, metrics_dir, predictions_dir):
        path.mkdir(parents=True, exist_ok=True)

    data = split_dataset(config)
    x_train, w_train, meta_train = prepare_windows(data["x_train"], config)
    y_train, _, _ = prepare_windows(data["y_train"], config)

    has_val = data["x_val"].size > 0
    if has_val:
        x_val, w_val, _ = prepare_windows(data["x_val"], config)
        y_val, _, _ = prepare_windows(data["y_val"], config)
    else:
        x_val = y_val = w_val = None

    hidden_sizes = tuple(int(x) for x in config.get(
        "hidden_sizes", [512, 256, 128, 128, 256, 512]
    ))
    model = build_ddae(
        int(config["window_size"]),
        hidden_sizes=hidden_sizes,
        output_activation=config.get("output_activation", "linear"),
        name=experiment,
    )

    transfer_path = config.get("transfer_from")
    if transfer_path and Path(transfer_path).exists():
        transfer_source = build_ddae(
            int(config.get("source_input_size", 256)),
            hidden_sizes=hidden_sizes,
            output_activation=config.get("source_output_activation", "linear"),
            name=f"{experiment}_source",
        )
        transfer_source.load_weights(transfer_path)
        layer_indices = [int(x) for x in config.get("transfer_layers", [2, 3, 4, 5, 6])]
        copied = transfer_weights(
            transfer_source,
            model,
            layer_indices=layer_indices,
            freeze=bool(config.get("freeze_transfer", False)),
        )
        print(f"transferred layers: {copied}")

    pretrained_model = None
    if config["loss"] == "regularized":
        pretrained_model = build_ddae(
            int(config["window_size"]),
            hidden_sizes=hidden_sizes,
            output_activation=config.get("output_activation", "linear"),
            name=f"{experiment}_anchor",
        )
        pretrained_model.set_weights(model.get_weights())
        pretrained_model.trainable = False

    loss_fn = resolve_loss(config["loss"], config, pretrained_model=pretrained_model)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(config["learning_rate"])),
        loss=loss_fn,
    )
    model.summary()

    best_weights = weights_dir / f"{experiment}_best.weights.h5"
    final_weights = weights_dir / f"{experiment}_final.weights.h5"
    history_csv = metrics_dir / f"{experiment}_history.csv"

    monitor = "val_loss" if has_val else "loss"
    callbacks = [
        keras.callbacks.CSVLogger(str(history_csv)),
        keras.callbacks.ModelCheckpoint(
            str(best_weights),
            monitor=monitor,
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.TerminateOnNaN(),
    ]
    patience = int(config.get("early_stopping_patience", 0))
    if patience > 0:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor=monitor,
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            )
        )
    stop_threshold = config.get("stop_threshold")
    if stop_threshold is not None:
        callbacks.append(
            ThresholdStopping(
                float(stop_threshold),
                monitor="loss",
                absolute=bool(config.get("stop_threshold_abs", False)),
            )
        )

    start = time.time()
    history = model.fit(
        x_train,
        y_train,
        sample_weight=w_train,
        validation_data=(x_val, y_val, w_val) if has_val else None,
        batch_size=int(config["batch_size"]),
        epochs=int(config["epochs"]),
        verbose=2,
        callbacks=callbacks,
        shuffle=bool(config.get("shuffle", True)),
    )
    elapsed = time.time() - start
    model.save_weights(str(final_weights))
    if best_weights.exists():
        model.load_weights(str(best_weights))

    if data["x_test"].size > 0:
        eval_split = "test"
    elif data["x_val"].size > 0:
        eval_split = "val"
    else:
        eval_split = "train"

    x_eval = data[f"x_{eval_split}"]
    y_eval = data[f"y_{eval_split}"]
    x_eval_windows, w_eval, meta_eval = prepare_windows(x_eval, config)
    prediction = model.predict(x_eval_windows, batch_size=int(config["batch_size"]), verbose=0)
    estimate = overlap_add(prediction, meta_eval)

    if eval_split == "test":
        clean_eval = data["clean_test"]
        noisy_eval = data["noisy_test"]
    elif eval_split == "val":
        clean_eval = data["y_val"] if data["is_synthetic"] else None
        noisy_eval = data["x_val"]
    else:
        clean_eval = data["y_train"] if data["is_synthetic"] else None
        noisy_eval = data["x_train"]
    metrics = evaluate_denoising(clean_eval, noisy_eval, estimate)
    metrics.update(
        {
            "experiment": experiment,
            "dataset": config["dataset"],
            "loss": config["loss"],
            "window_mode": config["window_mode"],
            "window_size": int(config["window_size"]),
            "output_activation": config.get("output_activation", "linear"),
            "params": count_params(model),
            "epochs_requested": int(config["epochs"]),
            "epochs_run": len(history.history["loss"]),
            "training_seconds": elapsed,
            "seconds_per_epoch": elapsed / max(1, len(history.history["loss"])),
            "eval_split": eval_split,
            "original_shape": list(data["original_shape"]) if "original_shape" in data else None,
            "noise_snr_db": data.get("noise_snr_db"),
            "residual_rms_ratio": float(
                np.sqrt(np.mean((noisy_eval - estimate) ** 2))
                / (np.sqrt(np.mean(noisy_eval ** 2)) + 1e-12)
            ),
        }
    )

    if "snrs_test" in data:
        snrs_test = np.asarray(data["snrs_test"], dtype=np.float32)
        metrics.update(
            {
                "test_input_snr_mean_db": float(np.mean(snrs_test)),
                "test_input_snr_min_db": float(np.min(snrs_test)),
                "test_input_snr_max_db": float(np.max(snrs_test)),
            }
        )
        np.save(predictions_dir / f"{experiment}_test_snrs.npy", snrs_test)

    np.save(predictions_dir / f"{experiment}_estimate.npy", estimate.astype(np.float32))
    np.save(
        predictions_dir / f"{experiment}_residual.npy",
        (noisy_eval - estimate).astype(np.float32),
    )
    np.save(predictions_dir / f"{experiment}_noisy.npy", noisy_eval.astype(np.float32))
    if clean_eval is not None:
        np.save(predictions_dir / f"{experiment}_clean.npy", clean_eval.astype(np.float32))
    with open(metrics_dir / f"{experiment}_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    with open(metrics_dir / f"{experiment}_config.yaml", "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=True)
    pd.DataFrame(history.history).to_csv(
        metrics_dir / f"{experiment}_history_full.csv", index_label="epoch"
    )
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
