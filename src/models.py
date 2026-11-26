from __future__ import annotations

import keras


def build_ddae(
    input_size: int,
    hidden_sizes: tuple[int, ...] = (512, 256, 128, 128, 256, 512),
    output_activation: str = "linear",
    name: str = "ddae",
) -> keras.Model:
    inputs = keras.Input(shape=(input_size,), name="input")
    x = inputs
    for i, hidden in enumerate(hidden_sizes, start=1):
        x = keras.layers.Dense(hidden, activation="relu", name=f"dense_{i}")(x)
    outputs = keras.layers.Dense(input_size, activation=output_activation, name="output")(x)
    return keras.Model(inputs, outputs, name=name)


def count_params(model: keras.Model) -> int:
    return int(model.count_params())


def transfer_weights(
    source: keras.Model,
    target: keras.Model,
    layer_indices: range = range(2, 7),
    freeze: bool = False,
) -> list[int]:
    copied = []
    for idx in layer_indices:
        src_layer = source.layers[idx]
        dst_layer = target.layers[idx]
        src_weights = src_layer.get_weights()
        dst_weights = dst_layer.get_weights()
        if len(src_weights) != len(dst_weights):
            raise ValueError(f"layer {idx}: weight count mismatch")
        for a, b in zip(src_weights, dst_weights):
            if a.shape != b.shape:
                raise ValueError(
                    f"layer {idx}: shape mismatch {a.shape} vs {b.shape}"
                )
        dst_layer.set_weights(src_weights)
        copied.append(idx)
    if freeze:
        for idx in layer_indices:
            target.layers[idx].trainable = False
    return copied


def model_summary(model: keras.Model) -> dict:
    return {
        "name": model.name,
        "params": count_params(model),
        "layers": [
            {
                "index": i,
                "name": layer.name,
                "output_shape": str(getattr(layer, "output_shape", None)),
                "params": int(layer.count_params()),
            }
            for i, layer in enumerate(model.layers)
        ],
    }
