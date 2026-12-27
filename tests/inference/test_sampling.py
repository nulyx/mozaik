import torch

from mozaik.inference import SamplingConfig, Utf8Constraint, sample_token
from mozaik.tokenizer import BOS_ID, END_ID, PAD_ID, VOCAB_SIZE


def test_greedy_is_deterministic():
    logits = torch.randn(VOCAB_SIZE)
    logits[65] = 100.0
    cfg = SamplingConfig(temperature=0.0, repetition_penalty=1.0)
    assert sample_token(logits, cfg) == 65


def test_seeded_sampling_is_reproducible():
    logits = torch.randn(VOCAB_SIZE)
    cfg = SamplingConfig(temperature=1.0, top_p=1.0, repetition_penalty=1.0, utf8_constraint=False)
    a = [sample_token(logits, cfg, generator=torch.Generator().manual_seed(7)) for _ in range(5)]
    b = [sample_token(logits, cfg, generator=torch.Generator().manual_seed(7)) for _ in range(5)]
    assert a == b


def test_pad_and_bos_never_sampled():
    logits = torch.full((VOCAB_SIZE,), -10.0)
    logits[PAD_ID] = logits[BOS_ID] = 100.0
    cfg = SamplingConfig(temperature=0.0)
    assert sample_token(logits, cfg) not in (PAD_ID, BOS_ID)


def test_top_k_one_is_argmax():
    logits = torch.randn(VOCAB_SIZE)
    logits[10] = 50
    cfg = SamplingConfig(temperature=1.0, top_k=1, repetition_penalty=1.0)
    assert sample_token(logits, cfg, generator=torch.Generator().manual_seed(0)) == 10


def test_utf8_constraint():
    c = Utf8Constraint()
    assert not c.allowed()[0x80]  # continuation byte cannot start a character
    c.update(0xC3)  # lead byte of a 2-byte character
    mask = c.allowed()
    assert mask[0xA7] and not mask[ord("a")]
    c.update(0xA7)
    assert c.allowed()[ord("a")]


def test_utf8_constraint_blocks_stop_inside_character():
    logits = torch.full((VOCAB_SIZE,), -10.0)
    logits[END_ID] = 100.0
    logits[0xA7] = 0.0
    c = Utf8Constraint()
    c.update(0xC3)
    assert sample_token(logits, SamplingConfig(temperature=0.0), constraint=c) == 0xA7


def test_repetition_penalty_lowers_repeated_tokens():
    logits = torch.zeros(VOCAB_SIZE)
    logits[1] = 2.0
    logits[2] = 1.9
    cfg = SamplingConfig(temperature=0.0, repetition_penalty=1.5, utf8_constraint=False)
    assert sample_token(logits, cfg, recent=[1]) == 2
