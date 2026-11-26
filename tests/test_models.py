import keras

from src.models import build_ddae, count_params, transfer_weights


def test_parameter_counts():
    synthetic = build_ddae(256)
    field = build_ddae(512)
    assert count_params(synthetic) == 608_256
    assert count_params(field) == 870_656


def test_transfer_weights():
    source = build_ddae(256)
    target = build_ddae(512)
    copied = transfer_weights(source, target)
    assert copied == [2, 3, 4, 5, 6]
    for idx in copied:
        for a, b in zip(source.layers[idx].get_weights(), target.layers[idx].get_weights()):
            assert (a == b).all()
