# Seslem

Sıfırdan eğitilen, hece tabanlı, hiyerarşik bir Türkçe dil modeli.

Metin hecelere bölünür, nedensel bir CNN her 8 heceyi tek bir bloğa sıkıştırır,
~270M parametreli bir transformer bu bloklar üzerinde çalışır ve küçük bir yerel
decoder blokları tekrar hecelere açar.

> Durum: geliştirme aşamasında. Plan için [PLAN.md](PLAN.md), ilerleme için [DEVLOG.md](DEVLOG.md).

## Klasörler

| Klasör | İçerik |
|---|---|
| `tokenizer/` | Heceleme, sözlük, harf ve bayt yedeği |
| `data/` | İndirme, temizleme, tokenize etme, blok hizalaması |
| `model/` | CNN encoder, global transformer, yerel decoder |
| `train/` | Eğitim döngüsü, checkpoint'ler, Colab notebook'ları |
| `eval/` | BPB ve Türkçe testler |
| `docs/` | Mimari ve tasarım notları |

## Lisans

Apache 2.0
