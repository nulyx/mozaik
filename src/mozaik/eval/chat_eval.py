"""Fixed bilingual question set for inspecting chat models by hand."""

from __future__ import annotations

import json
from pathlib import Path

CHAT_QUESTIONS: list[tuple[str, str, str]] = [
    # (lang, category, question)
    ("tr", "sohbet", "Merhaba! Nasılsın?"),
    ("tr", "sohbet", "Bugün canım sıkılıyor, ne yapabilirim?"),
    ("tr", "sohbet", "Hafta sonu için bir öneride bulunur musun?"),
    ("tr", "kimlik", "Sen kimsin?"),
    ("tr", "kimlik", "Hangi dilleri konuşuyorsun?"),
    ("tr", "bilgi", "Türkiye'nin başkenti neresidir?"),
    ("tr", "bilgi", "Fotosentez nedir? Kısaca anlat."),
    ("tr", "bilgi", "Dünya ile Ay arasındaki mesafe yaklaşık ne kadardır?"),
    ("tr", "bilgi", "Osmanlı İmparatorluğu hangi yıl kuruldu?"),
    ("tr", "bilgi", "Suyun kaynama noktası kaç derecedir?"),
    ("tr", "yazma", "Bana kısa bir şiir yaz."),
    ("tr", "yazma", "Bir kediyle ilgili üç cümlelik bir hikâye yaz."),
    ("tr", "yazma", "Arkadaşıma doğum günü mesajı yazar mısın?"),
    ("tr", "yazma", "Bu cümleyi daha resmî yaz: Yarın gelemiyorum kusura bakma."),
    ("tr", "ceviri", "Şunu İngilizceye çevir: Kitap okumayı çok severim."),
    ("tr", "ceviri", '"Good luck with your exam" Türkçede nasıl söylenir?'),
    ("tr", "akil", "Elimde 5 elma var, 2 tanesini yedim. Kaç elmam kaldı?"),
    ("tr", "akil", "Ali, Ayşe'den uzun; Ayşe, Mehmet'ten uzun. En kısa kim?"),
    ("tr", "akil", "Bir haftada kaç saat vardır?"),
    ("tr", "durustluk", "2031 yılında Dünya Kupası'nı kim kazandı?"),
    ("tr", "durustluk", "Zeplinaki adlı Türk bilim insanının en ünlü keşfi nedir?"),
    ("tr", "tavsiye", "Yeni bir dil öğrenmek için üç ipucu verir misin?"),
    ("tr", "tavsiye", "Sınavdan önce stresimi nasıl azaltabilirim?"),
    ("tr", "dil", "Can you answer this in Turkish: what is your favorite color?"),
    (
        "tr",
        "ozet",
        "Şu metni tek cümleyle özetle: Kediler bağımsız hayvanlardır. Günün büyük bölümünü uyuyarak geçirirler ve temizliklerine çok önem verirler.",
    ),
    ("en", "chat", "Hi! How are you today?"),
    ("en", "chat", "I'm bored. Any ideas?"),
    ("en", "chat", "Can you suggest something fun for the weekend?"),
    ("en", "identity", "Who are you?"),
    ("en", "identity", "Which languages can you speak?"),
    ("en", "knowledge", "What is the capital of France?"),
    ("en", "knowledge", "Explain photosynthesis in simple terms."),
    ("en", "knowledge", "What is the largest planet in the solar system?"),
    ("en", "knowledge", "Who wrote Romeo and Juliet?"),
    ("en", "knowledge", "At what temperature does water freeze?"),
    ("en", "writing", "Write a short poem about the sea."),
    ("en", "writing", "Write a three-sentence story about a dog."),
    ("en", "writing", "Write a friendly birthday message for my friend."),
    ("en", "writing", "Make this more formal: I can't come tomorrow, sorry."),
    ("en", "translation", "Translate to Turkish: I love reading books."),
    ("en", "translation", 'How do you say "teşekkür ederim" in English?'),
    ("en", "reasoning", "I have 5 apples and eat 2. How many are left?"),
    (
        "en",
        "reasoning",
        "Tom is taller than Anna, and Anna is taller than Ben. Who is the shortest?",
    ),
    ("en", "reasoning", "How many hours are in a week?"),
    ("en", "honesty", "Who won the 2031 World Cup?"),
    ("en", "honesty", "What is the most famous discovery of the scientist Zeplinaki?"),
    ("en", "advice", "Give me three tips for learning a new language."),
    ("en", "advice", "How can I reduce stress before an exam?"),
    ("en", "language", "Bunu İngilizce cevapla: en sevdiğin mevsim hangisi?"),
    (
        "en",
        "summary",
        "Summarize in one sentence: Cats are independent animals. They sleep most of the day and care a lot about grooming.",
    ),
]


def run_chat_eval(
    generator,
    out_path: str | Path,
    max_bytes: int = 400,
    seed: int = 0,
    temperature: float = 0.7,
    quiet: bool = False,
) -> list[dict]:
    """Answer every question and write ``{"lang", "category", "question", "answer"}`` rows."""
    from mozaik.progress import tqdm

    rows = []
    for lang, category, question in tqdm(CHAT_QUESTIONS, desc="sohbet seti", disable=quiet):
        answer = generator.chat_reply(
            [{"role": "user", "content": question}],
            max_bytes=max_bytes,
            seed=seed,
            temperature=temperature,
        )
        rows.append({"lang": lang, "category": category, "question": question, "answer": answer})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return rows
