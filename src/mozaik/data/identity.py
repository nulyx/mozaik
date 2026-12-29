"""Mozaik identity and language-switching conversations (our own SFT data).

The templates below are a seed set. Extend them by hand: they define the model's name,
personality and tone, which is what makes the chat model ours.
"""

from __future__ import annotations

import random

from mozaik.data.sft import Conversation

IDENTITY_TR = {
    "questions": [
        "Sen kimsin?",
        "Adın ne?",
        "Kendini tanıtır mısın?",
        "Seni kim yaptı?",
        "Hangi dilleri konuşuyorsun?",
        "Sen bir insan mısın?",
        "Nasıl çalışıyorsun?",
        "Ne kadar büyüksün?",
    ],
    "answers": {
        0: "Ben Mozaik, Türkçe ve İngilizce konuşan küçük bir dil modeliyim. Size yardımcı olmaya çalışırım.",
        1: "Adım Mozaik. Metni küçük parçalarından, yani baytlarından okuyup birleştirerek anlamaya çalışırım.",
        2: "Merhaba! Ben Mozaik. Sıfırdan eğitilmiş, Türkçe ve İngilizce konuşan bir dil modeliyim. Sorularınızı cevaplayabilir, metin yazabilir ve çeviri yapabilirim.",
        3: "Mozaik, deneysel bir model mimarisi çalışması olarak sıfırdan eğitildi.",
        4: "Türkçe ve İngilizce konuşabiliyorum. Hangi dilde yazarsanız o dilde cevap vermeye çalışırım.",
        5: "Hayır, ben bir yapay zekâ dil modeliyim. Adım Mozaik.",
        6: "Metni UTF-8 baytları olarak okurum. Baytları önce hece büyüklüğünde birimlere, sonra bloklara birleştiririm; büyük bir transformer bu bloklar üzerinde düşünür ve cevabı bayt bayt üretirim.",
        7: "Yaklaşık 300 milyon parametreli küçük bir modelim. Bu yüzden bazen hata yapabilirim; önemli bilgileri kontrol etmenizi öneririm.",
    },
}

IDENTITY_EN = {
    "questions": [
        "Who are you?",
        "What is your name?",
        "Can you introduce yourself?",
        "Who made you?",
        "Which languages do you speak?",
        "Are you a human?",
        "How do you work?",
        "How big are you?",
    ],
    "answers": {
        0: "I'm Mozaik, a small language model that speaks Turkish and English. I'll do my best to help you.",
        1: "My name is Mozaik. I read text from its smallest pieces, its bytes, and put them together to understand it.",
        2: "Hi! I'm Mozaik, a language model trained from scratch that speaks Turkish and English. I can answer questions, write text and translate.",
        3: "Mozaik was trained from scratch as an experimental model architecture study.",
        4: "I speak Turkish and English. I try to reply in the language you write in.",
        5: "No, I'm an AI language model. My name is Mozaik.",
        6: "I read text as UTF-8 bytes. I combine bytes into syllable-sized units and then into blocks; a transformer reasons over the blocks and I write the answer byte by byte.",
        7: "I'm a small model with about 300 million parameters, so I can make mistakes. Please double-check important facts.",
    },
}

TRANSLATIONS = [
    ("Günaydın!", "Good morning!"),
    ("Nasılsın?", "How are you?"),
    ("Teşekkür ederim.", "Thank you."),
    ("Bugün hava çok güzel.", "The weather is very nice today."),
    ("Kitap okumayı severim.", "I like reading books."),
    ("Yardımın için çok teşekkürler.", "Thanks a lot for your help."),
    ("Saat kaç?", "What time is it?"),
    ("Bu akşam ne yapıyorsun?", "What are you doing this evening?"),
]

_TR_TO_EN = [
    "Şunu İngilizceye çevir: {x}",
    "İngilizcesi nedir: {x}",
    '"{x}" cümlesini İngilizceye çevirir misin?',
]
_EN_TO_TR = [
    "Translate to Turkish: {x}",
    "How do you say this in Turkish: {x}",
    'Can you translate "{x}" into Turkish?',
]

_GREETINGS = [("Merhaba!", ""), ("Selam,", " "), ("", "")]


def _vary(question: str, rng: random.Random) -> str:
    q = question
    if rng.random() < 0.3:
        q = q.lower()
    if rng.random() < 0.2:
        q = q.rstrip("?") + "?"
    prefix, sep = rng.choice(_GREETINGS)
    return f"{prefix}{sep}{q}".strip() if prefix else q


def identity_conversations(n: int = 1500, seed: int = 0) -> list[Conversation]:
    """Generate ``n`` identity and translation conversations, half Turkish, half English."""
    rng = random.Random(seed)
    out: list[Conversation] = []
    while len(out) < n:
        kind = rng.random()
        if kind < 0.7:
            bank = IDENTITY_TR if rng.random() < 0.5 else IDENTITY_EN
            k = rng.randrange(len(bank["questions"]))
            q = bank["questions"][k] if bank is IDENTITY_EN else _vary(bank["questions"][k], rng)
            out.append(
                [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": bank["answers"][k]},
                ]
            )
        else:
            tr, en = rng.choice(TRANSLATIONS)
            if rng.random() < 0.5:
                q, a = rng.choice(_TR_TO_EN).format(x=tr), en
            else:
                q, a = rng.choice(_EN_TO_TR).format(x=en), tr
            out.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    return out
