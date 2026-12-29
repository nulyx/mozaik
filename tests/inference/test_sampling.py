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


def test_utf8_constraint_blocks_overlong_and_surrogates():
    # 0xE0: second byte must be 0xA0..0xBF (0x80..0x9F are overlong)
    c = Utf8Constraint()
    c.update(0xE0)
    m = c.allowed()
    assert not m[0x80] and not m[0x9F] and m[0xA0] and m[0xBF]

    # 0xED: second byte must be 0x80..0x9F (0xA0..0xBF are UTF-16 surrogates)
    c = Utf8Constraint()
    c.update(0xED)
    m = c.allowed()
    assert m[0x80] and m[0x9F] and not m[0xA0] and not m[0xBF]

    # 0xF0: second byte must be 0x90..0xBF; 0xF4: 0x80..0x8F
    c = Utf8Constraint()
    c.update(0xF0)
    m = c.allowed()
    assert not m[0x8F] and m[0x90] and m[0xBF]

    c = Utf8Constraint()
    c.update(0xF4)
    m = c.allowed()
    assert m[0x80] and m[0x8F] and not m[0x90]

    # Fuzz sampling with random logits must always produce valid UTF-8.
    rng = torch.Generator().manual_seed(0)
    c = Utf8Constraint()
    cfg = SamplingConfig(temperature=1.0, top_p=1.0, repetition_penalty=1.0, utf8_constraint=True)
    out = []
    for _ in range(500):
        tok = sample_token(torch.randn(VOCAB_SIZE, generator=rng), cfg, constraint=c, generator=rng)
        if tok >= 256:
            break
        c.update(tok)
        out.append(tok)
    while c.remaining:
        tok = sample_token(torch.randn(VOCAB_SIZE, generator=rng), cfg, constraint=c, generator=rng)
        c.update(tok)
        out.append(tok)
    bytes(out).decode("utf-8", errors="strict")


def test_repetition_penalty_lowers_repeated_tokens():
    logits = torch.zeros(VOCAB_SIZE)
    logits[1] = 2.0
    logits[2] = 1.9
    cfg = SamplingConfig(temperature=0.0, repetition_penalty=1.5, utf8_constraint=False)
    assert sample_token(logits, cfg, recent=[1]) == 2
    cfg_zero = SamplingConfig(
        temperature=0.0, repetition_penalty=1.5, repetition_window=0, utf8_constraint=False
    )
    assert sample_token(logits, cfg_zero, recent=[1]) == 1
    import pytest

    with pytest.raises(ValueError, match="repetition_penalty"):
        sample_token(logits, SamplingConfig(repetition_penalty=0.0), recent=[1])
