<div align="center">

# 🔤 Seslem

### Hece hece düşünen iki dilli dil modeli

*Sıfırdan eğitilen, hece tabanlı, hiyerarşik bir Türkçe–İngilizce LLM*

<br>

![Durum](https://img.shields.io/badge/durum-geliştirme-orange?style=for-the-badge)
![Sürüm](https://img.shields.io/badge/sürüm-0.1.0-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Lisans](https://img.shields.io/badge/lisans-Apache_2.0-green?style=for-the-badge)

![Parametre](https://img.shields.io/badge/parametre-~300M-8A2BE2?style=flat-square)
![Bağlam](https://img.shields.io/badge/bağlam-8.192_hece-ff69b4?style=flat-square)
![Sıkıştırma](https://img.shields.io/badge/sıkıştırma-8×-00bcd4?style=flat-square)
![Dil](https://img.shields.io/badge/dil-🇹🇷_Türkçe_%2B_🇬🇧_English-e30a17?style=flat-square)
![Veri](https://img.shields.io/badge/veri-~6B_hece-ffa000?style=flat-square)
![Donanım](https://img.shields.io/badge/donanım-15×T4-76B900?style=flat-square&logo=nvidia&logoColor=white)

</div>

---

## ✨ Seslem nedir?

**Seslem**, TDK sözlüğünde *hece* anlamına gelir. Bu proje, metni hecelere ayırarak çalışan,
**sıfırdan eğitilen** ve **Türkçe (%70) ile İngilizce (%30)** konuşan bir dil modelidir.

Çoğu dil modeli metni istatistiksel parçalara (BPE) böler. Seslem ise metni **hecelere** ayırır,
ardından her 8 heceyi tek bir bloğa sıkıştırarak büyük modelin **8 kat daha kısa** bir dizi
üzerinde çalışmasını sağlar.

> 💡 **Sonuç:** ~300M parametrelik kapasite, ~55M'lik bir modelin işlem maliyetiyle eğitilir.

---

## 🏗️ Mimari

```mermaid
flowchart LR
    A["📝 Metin"] --> B["🔤 Hece<br/>tokenizer"]
    B --> C["🧩 Hece<br/>gömmesi"]
    C --> D["🗜️ Nedensel CNN<br/>8 hece → 1 blok"]
    D --> E["🧠 Global<br/>Transformer<br/>~270M"]
    E --> F["🔓 Yerel<br/>decoder"]
    F --> G["✍️ Sonraki<br/>heceler"]

    classDef girdi fill:#e3f2fd,stroke:#1976d2,color:#0d47a1
    classDef sikistir fill:#fff3e0,stroke:#f57c00,color:#e65100
    classDef cekirdek fill:#f3e5f5,stroke:#7b1fa2,color:#4a148c
    classDef cikti fill:#e8f5e9,stroke:#388e3c,color:#1b5e20

    class A,B,C girdi
    class D sikistir
    class E cekirdek
    class F,G cikti
```

| Parça | Görev | Parametre |
|:--|:--|--:|
| 🔤 **Hece tokenizer** | Metni hecelere böler; bilinmeyeni harf ve bayta düşürür | — |
| 🗜️ **CNN encoder** | Heceleri gömer, her 8 heceyi tek bir blok vektörüne sıkıştırır | ~13M |
| 🧠 **Global transformer** | 1.024 blok üzerinde asıl düşünmeyi yapar | ~271M |
| 🔓 **Yerel decoder** | Blok özetinden heceleri tek tek üretir | ~10M |

📖 Ayrıntılar: [docs/mimari.md](docs/mimari.md) · 🏋️ Eğitim: [docs/egitim.md](docs/egitim.md)

---

## 🔤 Hece tokenizer

```
"Bugün hava çok güzel"
   ↓
⟨B⟩ bu · gün · ▁ha · va · ▁çok · ▁gü · zel

"It is a beautiful day"
   ↓
⟨B:en⟩ it · ▁is · ▁a · ▁beau · ti · ful · ▁day
```

- ✅ **İki dilli:** Dil kelime düzeyinde seçilir; Türkçe kural tabanlı, İngilizce heceleme kalıplarıyla hecelenir
- ✅ **Kayıpsız:** `decode(encode(metin)) == metin`
- ✅ **Bilinmeyen token yok:** Sözlükte olmayan hece → harfler → UTF-8 baytları
- ✅ **Rakamlar tek tek:** `2026` → `2 · 0 · 2 · 6`
- ✅ **Büyük harf işareti:** `Ankara` → `⟨B⟩ an · ka · ra`
- ✅ **Boşluk öneki:** Kelimeden önceki boşluk `▁` olarak heceye eklenir

📖 Ayrıntılar: [docs/tokenizer.md](docs/tokenizer.md) · 📚 Veri setleri: [docs/veri.md](docs/veri.md)

---

## 🗺️ Yol haritası

| | Aşama | Durum |
|:-:|:--|:-:|
| 1️⃣ | Veri hattı ve hece tokenizer | 🔜 |
| 2️⃣ | Pilot (20M): sözlük boyutu, 4× / 8× sıkıştırma | ⏳ |
| 3️⃣ | Temel model: hece + standart transformer | ⏳ |
| 4️⃣ | Hiyerarşik Seslem-300M | ⏳ |
| 5️⃣ | Sohbet eğitimi (SFT) | ⏳ |
| 6️⃣ | Karşılaştırma ve rapor | ⏳ |
| 7️⃣ | Hugging Face'te yayın ve demo | ⏳ |

📋 Tam plan: [PLAN.md](PLAN.md) · 📓 Günlük: [DEVLOG.md](DEVLOG.md)

---

## 📁 Proje yapısı

```
seslem/
├── 📦 src/seslem/
│   ├── tokenizer/   🔤 heceleme, sözlük, yedekler
│   ├── data/        📚 veri hattı, blok hizalaması
│   ├── model/       🧠 encoder, transformer, decoder
│   ├── train/       🏋️ eğitim döngüsü
│   └── eval/        📊 değerlendirme
├── 🧪 tests/
├── ▶️ scripts/      çalıştırma betikleri
├── 📓 notebooks/    Colab notebook'ları
└── 📖 docs/
```

---

## 🚀 Kurulum

```bash
git clone https://github.com/nulyx/seslem
cd seslem
pip install -e ".[dev]"          # geliştirme
pip install -e ".[dev,train]"    # eğitim (PyTorch ile)
```

```bash
ruff check . && ruff format --check .   # lint
pytest                                  # testler
```

🛠️ Geliştirme rehberi: [docs/gelistirme.md](docs/gelistirme.md) · 🤖 Ajan kuralları: [AGENTS.md](AGENTS.md)

---

## 🙏 Teşekkür

- **HeceTokenizer** (Gulgonul, 2026): Türkçe için hece tabanlı tokenizasyon üzerine öncü çalışma.
- **MegaByte** ve **Byte Latent Transformer** (Meta): Hiyerarşik, blok tabanlı model fikri.
- **FineWeb2** (Hugging Face): Türkçe ön eğitim verisi.

---

<div align="center">

**Apache 2.0** ile lisanslanmıştır · 🇹🇷 🇬🇧 hece hece

</div>
