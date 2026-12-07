import re

import numpy as np
import pytest

from scifact_search.retrieval.encoders import (
    ALL_CONFIGS,
    ENCODER_CONFIGS,
    encode_texts,
    get_encoder_config,
    select_device,
)

from conftest import FakeEncoder


def test_config_keys_match_names():
    assert all(key == config.name for key, config in ENCODER_CONFIGS.items())


def test_every_model_is_pinned_to_a_commit():
    for config in ALL_CONFIGS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", config.revision), config.name


def test_unknown_encoder_lists_options():
    with pytest.raises(ValueError, match="minilm"):
        get_encoder_config("bge")


def test_select_device_explicit_cpu():
    assert select_device("cpu") == "cpu"


def test_select_device_auto_returns_known_device():
    assert select_device() in ("cpu", "mps", "cuda")


def test_select_device_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown device"):
        select_device("tpu")


def test_select_device_rejects_unavailable():
    import torch
    if torch.cuda.is_available():
        pytest.skip("CUDA is available here")
    with pytest.raises(ValueError, match="not available"):
        select_device("cuda")


def test_encode_texts_applies_prefix_and_returns_float32():
    model = FakeEncoder()
    out = encode_texts(model, ["a", "b"], prefix="query: ", normalize=False)
    assert model.calls[0]["texts"] == ["query: a", "query: b"]
    assert out.dtype == np.float32 and out.shape == (2, 3)
    assert out.flags["C_CONTIGUOUS"]


def test_encode_texts_normalizes_when_asked():
    out = encode_texts(FakeEncoder(), ["a"], prefix="", normalize=True)
    assert np.isclose(np.linalg.norm(out[0]), 1.0)


def test_empty_prefix_overrides_model_default_prompt():
    model = FakeEncoder(default_prompt="DEFAULT ")
    encode_texts(model, ["a"], prefix="", normalize=False)
    assert model.calls[0]["texts"] == ["a"]


def test_encode_texts_rejects_wrong_row_count():
    class Broken(FakeEncoder):
        def encode(self, sentences, **kwargs):
            return super().encode(sentences, **kwargs)[:1]

    with pytest.raises(ValueError, match="shape"):
        encode_texts(Broken(), ["a", "b"], prefix="", normalize=False)
