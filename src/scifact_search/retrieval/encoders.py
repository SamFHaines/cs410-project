from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Protocol

import numpy as np

DEVICES = ("cpu", "mps", "cuda")


class Encoder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        prompt: str,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    name: str
    model_id: str
    max_seq_length: int
    dimension: int
    revision: str
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True


ENCODER_CONFIGS = MappingProxyType(
    {
        "e5-base": EncoderConfig(
            name="e5-base",
            model_id="intfloat/e5-base-v2",
            revision="f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
            max_seq_length=512,
            dimension=768,
            query_prefix="query: ",
            document_prefix="passage: ",
        ),
        "minilm": EncoderConfig(
            name="minilm",
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            max_seq_length=256,
            dimension=384,
        ),
        "bge-base": EncoderConfig(
            name="bge-base",
            model_id="BAAI/bge-base-en-v1.5",
            revision="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
            max_seq_length=512,
            dimension=768,
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
        "pubmedbert": EncoderConfig(
            name="pubmedbert",
            model_id="pritamdeka/S-PubMedBert-MS-MARCO",
            revision="96786c7024f95c5aac7f2b9a18086c7b97b23036",
            max_seq_length=350,
            dimension=768,
            normalize=False,
        ),
        "bge-small": EncoderConfig(
            name="bge-small",
            model_id="BAAI/bge-small-en-v1.5",
            revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            max_seq_length=512,
            dimension=384,
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
    }
)


ABLATION_CONFIGS = MappingProxyType(
    {
        "bge-base-noprefix": replace(
            ENCODER_CONFIGS["bge-base"], name="bge-base-noprefix", query_prefix=""
        ),
        "e5-base-noprefix": replace(
            ENCODER_CONFIGS["e5-base"], name="e5-base-noprefix", query_prefix="", document_prefix=""
        ),
        "e5-base-noqueryprefix": replace(
            ENCODER_CONFIGS["e5-base"], name="e5-base-noqueryprefix", query_prefix=""
        ),
    }
)
assert not ENCODER_CONFIGS.keys() & ABLATION_CONFIGS.keys()
ALL_CONFIGS = MappingProxyType({**ENCODER_CONFIGS, **ABLATION_CONFIGS})


def get_encoder_config(name: str) -> EncoderConfig:
    try:
        return ALL_CONFIGS[name]
    except KeyError:
        available_options = ", ".join(sorted(ALL_CONFIGS))
        raise ValueError(f"Unknown encoder {name!r}. Valid options: {available_options}") from None


def select_device(preferred: str | None = None) -> str:
    import torch

    available = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    if preferred is not None:
        if preferred not in available:
            raise ValueError(f"Unknown device {preferred!r}. Valid options: {', '.join(DEVICES)}")
        if not available[preferred]:
            raise ValueError(f"Device {preferred!r} is not available on this machine.")
        return preferred
    for device in ("cuda", "mps"):
        if available[device]:
            return device
    return "cpu"


def load_encoder(config: EncoderConfig, device: str | None = None) -> Encoder:
    device = select_device(device)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.model_id, revision=config.revision, device=device)
    model.max_seq_length = config.max_seq_length
    if model.get_embedding_dimension() != config.dimension:
        raise ValueError(
            f"{config.model_id} produces {model.get_embedding_dimension()}-dimensional "
            f"embeddings, but its config says {config.dimension}."
        )
    return model


def encode_texts(
    model: Encoder,
    texts: Sequence[str],
    *,
    prefix: str,
    normalize: bool,
    batch_size: int = 32,
    show_progress: bool = False,
) -> np.ndarray:
    # An explicit prompt (even "") stops sentence-transformers applying a model's default prompt.
    embeddings = model.encode(
        list(texts),
        prompt=prefix,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError(f"Encoder returned shape {embeddings.shape} for {len(texts)} texts.")
    return embeddings
