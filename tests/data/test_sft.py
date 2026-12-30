import numpy as np

from mozaik.data.identity import identity_conversations
from mozaik.data.sft import (
    SftDataset,
    adapt_dolly,
    adapt_messages,
    adapt_wiki_qa,
    normalize_conversation,
    oasst_conversations,
    read_jsonl,
    write_jsonl,
)
from mozaik.tokenizer import BLOCK_SIZE, PAD_ID

CONV = [{"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "Selam!"}]


def test_normalize_maps_roles_and_drops_system():
    conv = normalize_conversation(
        [
            {"role": "system", "content": "x"},
            {"from": "human", "value": "a"},
            {"from": "gpt", "value": "b"},
        ]
    )
    assert conv == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]


def test_normalize_rejects_bad_conversations():
    assert normalize_conversation([{"role": "assistant", "content": "a"}]) is None
    assert (
        normalize_conversation([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
        is None
    )
    assert normalize_conversation([*CONV, {"role": "tool", "content": "x"}]) is None
    tool = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "tool_calls": [1]},
    ]
    assert normalize_conversation(tool) is None


def test_adapters():
    assert adapt_messages({"messages": CONV}) == [CONV]
    assert adapt_messages({"messages": CONV, "tools": "[...]"}) == []
    assert (
        adapt_dolly({"instruction": "Soru", "context": "", "response": "Cevap"})[0][1]["content"]
        == "Cevap"
    )
    qa = adapt_wiki_qa(
        {"aiResponse": [{"input": "S1", "output": "C1"}, {"input": "S2", "output": "C2"}]}
    )
    assert len(qa) == 2


def test_oasst_tree():
    rows = [
        {"message_id": "1", "parent_id": None, "role": "prompter", "text": "Soru", "lang": "tr"},
        {
            "message_id": "2",
            "parent_id": "1",
            "role": "assistant",
            "text": "İyi",
            "lang": "tr",
            "rank": 0,
        },
        {
            "message_id": "3",
            "parent_id": "1",
            "role": "assistant",
            "text": "Kötü",
            "lang": "tr",
            "rank": 1,
        },
        {"message_id": "4", "parent_id": None, "role": "prompter", "text": "Q", "lang": "en"},
    ]
    convs = list(oasst_conversations(rows, "tr"))
    assert convs == [[{"role": "user", "content": "Soru"}, {"role": "assistant", "content": "İyi"}]]

    # A trailing unanswered prompter turn should be trimmed instead of dropping the conversation.
    rows_with_tail = [
        *rows,
        {"message_id": "5", "parent_id": "2", "role": "prompter", "text": "Devam?", "lang": "tr"},
    ]
    assert list(oasst_conversations(rows_with_tail, "tr")) == convs

    # Cycles in malformed trees must terminate instead of hanging.
    cyclic = [
        {"message_id": "1", "parent_id": None, "role": "prompter", "text": "Soru", "lang": "tr"},
        {"message_id": "2", "parent_id": "1", "role": "assistant", "text": "Cevap", "lang": "tr"},
        {"message_id": "1", "parent_id": "2", "role": "prompter", "text": "Döngü", "lang": "tr"},
    ]
    assert list(oasst_conversations(cyclic, "tr")) == []


def test_identity_conversations():
    convs = identity_conversations(200, seed=0)
    assert len(convs) == 200
    assert all(normalize_conversation(c) == c for c in convs)
    questions = [c[0]["content"] for c in convs]
    assert not any("Merhaba!" in q and not q.startswith("Merhaba! ") for q in questions)
    assert any(not q.endswith("?") for q in questions)
    text = " ".join(c[1]["content"] for c in convs)
    assert "Mozaik" in text


def test_dataset_batches(tmp_path):
    write_jsonl(tmp_path / "t.jsonl", [{"messages": CONV}] * 5)
    assert len(read_jsonl(tmp_path / "t.jsonl")) == 5
    ds = SftDataset.from_jsonl(tmp_path / "t.jsonl", seq_len=1024)
    batches = list(ds.batches(batch_size=2, seed=0))
    assert len(batches) == 3
    ids, mask = batches[0]
    assert ids.shape[1] % BLOCK_SIZE == 0
    assert ids.dtype == np.uint16 and mask.dtype == bool
    assert not mask[ids == PAD_ID].any()
    assert mask.any()


def test_dataset_drops_long_conversations():
    long_conv = [{"role": "user", "content": "x" * 700}, {"role": "assistant", "content": "y"}]
    ds = SftDataset([CONV, long_conv], seq_len=528)
    assert len(ds) == 1 and ds.dropped == 1


def test_dataset_bucketing_reduces_padding_and_packing_combines_short_convs():
    short = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba!"}]
    long = [
        {"role": "user", "content": "Anlat " * 80},
        {"role": "assistant", "content": "Cevap " * 80},
    ]
    convs = [short] * 20 + [long] * 20
    ds = SftDataset(convs, seq_len=2048)
    pad_unbucketed = sum(
        int((ids == PAD_ID).sum()) for ids, _ in ds.batches(4, seed=0, bucket=False)
    )
    pad_bucketed = sum(int((ids == PAD_ID).sum()) for ids, _ in ds.batches(4, seed=0, bucket=True))
    assert pad_bucketed < pad_unbucketed

    packed = SftDataset([short] * 10, seq_len=2048, pack=True)
    assert packed.num_conversations == 10 and len(packed) < 10
    for ids, mask in packed.items:
        assert len(ids) <= 2048 and len(ids) % BLOCK_SIZE == 0
        assert not mask[ids == PAD_ID].any() and mask.any()


def test_dataset_uses_the_model_layout():
    from mozaik.tokenizer import BlockLayout

    fixed = SftDataset([CONV] * 3, seq_len=1024, layout=BlockLayout("fixed", 16))
    word = SftDataset([CONV] * 3, seq_len=1024)
    for ds, size in ((fixed, 16), (word, BLOCK_SIZE)):
        ids, mask = next(ds.batches(2, shuffle=False))
        assert ids.shape[1] % size == 0 and not mask[ids == PAD_ID].any()
    assert len(word.items[0][0]) > len(fixed.items[0][0])  # pads after the closing spaces
