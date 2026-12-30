"""Packed documents are computed exactly as if each one stood alone (docs/tasarim/mimari.md)."""

import pytest
import torch

from block_modes import MODES, perturbed, tiny
from mozaik.model.layers import Boundaries, CausalDWConv
from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt
from mozaik.tokenizer.layout import encode_document

TEXTS = [
    "Birinci belge burada bitiyor ve biraz daha uzun bir metin.",
    "kısa",  # a single block: the tightest case for the unit convolutions
    "İkinci belge: merhaba dünya, bu bir denemedir. " * 2,
    "Third one, in English.",
]


def _docs(cfg) -> list[list[int]]:
    return [encode_document(text, cfg.layout) for text in TEXTS]


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_packed_documents_match_standalone(mode):
    m = perturbed(tiny(mode))
    docs = _docs(m.cfg)
    packed, packed_mtp = m(torch.tensor([sum(docs, [])]), return_mtp=True)
    offset = 0
    for doc in docs:
        alone, alone_mtp = m(torch.tensor([doc]), return_mtp=True)
        end = offset + len(doc)
        assert torch.allclose(packed[0, offset:end], alone[0], atol=1e-5)
        # MTP position t predicts byte t + 1; the last one of a document crosses into the next.
        n = len(doc) - 1
        assert torch.allclose(packed_mtp[0][0, offset : offset + n], alone_mtp[0][0], atol=1e-5)
        offset = end


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_packed_conversations_match_standalone(mode):
    m = perturbed(tiny(mode, max_seq_len=1536))  # the system prompt is long
    convs = [
        encode_chat(
            with_system_prompt(
                [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            ),
            layout=m.cfg.layout,
        ).ids
        for q, a in (("Merhaba!", "Merhaba, nasılsın?"), ("What is 2+2?", "4."))
    ]
    packed = m(torch.tensor([convs[0] + convs[1]]))
    assert torch.allclose(packed[0, len(convs[0]) :], m(torch.tensor([convs[1]]))[0], atol=1e-5)


@pytest.mark.parametrize("mode", MODES)
def test_packed_training_with_gradient_checkpointing(mode):
    """Training mode with checkpointing gives the same logits and gradients."""
    ids = torch.tensor([sum(_docs(tiny(mode)), [])])
    outs = []
    for enabled in (False, True):
        m = perturbed(tiny(mode)).train()
        m.set_gradient_checkpointing(enabled)
        logits = m(ids)
        logits.float().pow(2).mean().backward()
        outs.append((logits.detach(), m.encoder.byte_stack.blocks[0].conv.weight.grad.clone()))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-6)
    assert torch.allclose(outs[0][1], outs[1][1], atol=1e-6)


@pytest.mark.parametrize("kernel,period", [(7, 24), (7, 16), (5, 6), (5, 4), (3, 2)])
@torch.no_grad()
def test_conv_with_boundaries_matches_separate_documents(kernel, period):
    torch.manual_seed(kernel)
    conv = CausalDWConv(6, kernel)
    torch.nn.init.normal_(conv.weight)
    torch.nn.init.normal_(conv.bias)
    t = period * 7 - 1  # not a multiple of the period (as for the MTP head)
    x = torch.randn(2, t, 6)
    starts = torch.zeros(2, 7, dtype=torch.bool)
    starts[0, [1, 2, 5]] = True  # back-to-back one-block documents
    starts[1, 3] = True
    bounds = Boundaries(starts, period)
    y, state = conv(x, bounds=bounds)
    for b in range(2):
        cuts = [0, *bounds.positions(t)[b].nonzero().flatten().tolist(), t]
        for start, end in zip(cuts, cuts[1:], strict=False):
            ref, ref_state = conv(x[b : b + 1, start:end])
            assert torch.allclose(y[b, start:end], ref[0], atol=1e-5)
        assert torch.allclose(state[b], ref_state[0], atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_config_rejects_kernels_wider_than_document_spacing(mode):
    cfg = tiny(mode)
    with pytest.raises(ValueError, match="unit_kernel"):
        tiny(mode, unit_kernel=cfg.units_per_block + 2)
    with pytest.raises(ValueError, match="byte_kernel"):
        tiny(mode, byte_kernel=cfg.block_size + 2)
