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

# Hierarchy: 4 bytes form a unit; units form a block.
UNIT_SIZE = 4

# Default: word-bounded blocks. A block is a 24-position slot (6 units) that closes at the
# first whitespace once it holds 16 tokens (or when the slot is full); the rest of the slot is
# <pad>. The alternative is fixed blocks of 16 bytes (4 units) that are always full.
BLOCK_MODES = ("word", "fixed")
BLOCK_MODE = "word"
UNITS_PER_BLOCK = 6
BLOCK_SIZE = UNIT_SIZE * UNITS_PER_BLOCK
WORD_MIN_FILL = 16
FIXED_UNITS_PER_BLOCK = 4
FIXED_BLOCK_SIZE = UNIT_SIZE * FIXED_UNITS_PER_BLOCK

# Whitespace bytes that may close a word-bounded block: space, tab, \n, \r.
WHITESPACE = (0x20, 0x09, 0x0A, 0x0D)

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

# Tokens that always close their block: the end of a document or of a chat message.
BLOCK_CLOSERS = (EOS_ID, END_ID)

# Targets that are never learned: padding and document starts (unpredictable).
IGNORED_TARGETS = frozenset({PAD_ID, BOS_ID})
