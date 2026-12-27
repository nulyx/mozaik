"""Vocabulary and layout constants shared by the whole project."""

# Bytes 0-255 map to themselves. Special tokens follow.
NUM_BYTES = 256

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
SYSTEM_ID = 259
USER_ID = 260
ASSISTANT_ID = 261
END_ID = 262

# 263-271 are reserved for future use.
VOCAB_SIZE = 272

# Hierarchy: 4 bytes form a unit, 4 units form a block (16 bytes).
UNIT_SIZE = 4
UNITS_PER_BLOCK = 4
BLOCK_SIZE = UNIT_SIZE * UNITS_PER_BLOCK

ROLE_TO_ID = {
    "system": SYSTEM_ID,
    "user": USER_ID,
    "assistant": ASSISTANT_ID,
}

SPECIAL_TOKENS = {
    PAD_ID: "<pad>",
    BOS_ID: "<bos>",
    EOS_ID: "<eos>",
    SYSTEM_ID: "<|system|>",
    USER_ID: "<|user|>",
    ASSISTANT_ID: "<|assistant|>",
    END_ID: "<|end|>",
}

# Targets that are never learned: padding and document starts (unpredictable).
IGNORED_TARGETS = frozenset({PAD_ID, BOS_ID})
