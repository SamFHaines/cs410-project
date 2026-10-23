from dataclasses import dataclass
from types import MappingProxyType

@dataclass(frozen=True, slots=True)
class EncoderConfig:
    name: str
    model_id: str
    max_seq_length: int
    dimension: int
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True

ENCODER_CONFIGS = MappingProxyType({
    "e5-base": EncoderConfig(
        name="e5-base",
        model_id="intfloat/e5-base-v2",
        max_seq_length=512,
        dimension=768,
        query_prefix="query: ",
        document_prefix="passage: ",
    ),
    "minilm": EncoderConfig(
        name="minilm",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        max_seq_length=256,
        dimension=384,
    ),
    "bge-base": EncoderConfig(
        name="bge-base",
        model_id="BAAI/bge-base-en-v1.5",
        max_seq_length=512,
        dimension=768,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "pubmedbert": EncoderConfig(
        name="pubmedbert",
        model_id="pritamdeka/S-PubMedBert-MS-MARCO",
        max_seq_length=350,
        dimension=768,
        normalize=False,
    ),
    "bge-small": EncoderConfig(
        name="bge-small",
        model_id="BAAI/bge-small-en-v1.5",
        max_seq_length=512,
        dimension=384,
        query_prefix="Represent this sentence for searching relevant passages: ",
    )
})


def get_encoder_config(name: str) -> EncoderConfig:
    try:
        return ENCODER_CONFIGS[name]
    except KeyError:
        available_options = ", ".join(sorted(ENCODER_CONFIGS))
        raise ValueError(f"Unknown encoder {name!r}. Valid options: {available_options}") from None
