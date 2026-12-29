"""Inference: cached generation (KV and conv state), sampling, streaming UTF-8 decoding, chat."""

from mozaik.inference.cache import BatchedGenerationState, GenerationState
from mozaik.inference.chat import ChatSession
from mozaik.inference.generator import Generator, resolve_precision, stop_mark
from mozaik.inference.quantization import (
    Int4Linear,
    dynamic_int8,
    fake_quantize,
    is_quantized,
    model_precision_name,
    model_weight_bytes,
    quantize_int4,
    weight_bytes,
)
from mozaik.inference.sampling import SamplingConfig, Utf8Constraint, sample_token
from mozaik.inference.utf8_decoder import StreamDecoder

__all__ = [
    "BatchedGenerationState",
    "ChatSession",
    "GenerationState",
    "Generator",
    "Int4Linear",
    "SamplingConfig",
    "StreamDecoder",
    "Utf8Constraint",
    "dynamic_int8",
    "fake_quantize",
    "is_quantized",
    "model_precision_name",
    "model_weight_bytes",
    "quantize_int4",
    "resolve_precision",
    "sample_token",
    "stop_mark",
    "weight_bytes",
]
