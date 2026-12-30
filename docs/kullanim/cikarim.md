# Çıkarım (Inference)

Eğitilmiş Mozaik ile metin üretmek ve sohbet etmek. Kod: `src/mozaik/inference/` ·
Betikler: `scripts/pilot/generate.py`, `scripts/base/generate.py`, `scripts/sft/chat.py`

## Kullanım

```bash
# Text completion (pilot or base model); without --prompt it asks for prompts interactively
python scripts/pilot/generate.py --prompt "Bir varmış bir yokmuş," --max-bytes 300 --temperature 0.8
python scripts/base/generate.py

# Interactive chat (SFT model)
python scripts/sft/chat.py
```

Her çıktının sonunda neden bittiği yazar: `(eos)` ya da `(end)` modelin kendisi bitirdiğini,
`(sınır)` `--max-bytes`'a ya da bağlam penceresinin sonuna ulaşıldığını gösterir. İşaret metnin
parçası değildir; sohbet geçmişine eklenmez. Kodda aynı bilgi `generator.last_stop`'ta
(`"eos"`, `"end"`, `"limit"`); `generate.py --prompt-file` çıktısında `stop` alanında.

```python
from mozaik.inference import Generator

generator = Generator.load("checkpoints/sft/mozaik-300m-chat.pt")  # device and precision: auto
for chunk in generator.chat_stream([{"role": "user", "content": "Merhaba!"}], temperature=0.7):
    print(chunk, end="", flush=True)

print(generator.complete("Bir varmış bir yokmuş,", max_bytes=200, seed=1))
```

## Üretim döngüsü

Mozaik üç düzeyde çalışır; her parça yalnızca gerektiğinde çalışır:

| Parça | Ne zaman çalışır? |
|---|---|
| Global transformer | Blok tamamlanınca (kelime sınırlı bloklarda ortalama ~20 baytta, sabit bloklarda 16 baytta bir) |
| Encoder 2 + Decoder 2 | 4 konumda bir (birim tamamlanınca) |
| Encoder 1 + Decoder 1 | Her konumda |

```
1. Ön doldurma (prefill): İstemi modelin blok düzenine diz (Generator.arrange_prompt; kelime
   sınırlı blokta kapanan boşluklardan sonra dolgu eklenir) ve tek seferde işle. Tam blokları
   global transformer'dan geçir, KV önbelleğini ve konvolüsyon durumlarını doldur.
2. Mevcut bloğun özetini (son tam bloğun çıktısı) ve birim bağlamını hazırla.
3. Decoder 1 ile bir bayt örnekle → çıktıya ekle → konvolüsyon durumunu güncelle.
4. Bayt bloğu kapatıyorsa (kelime sınırlı blokta en az 16 konumdan sonra bir boşluk; iki modda
   <eos> / <|end|>) yuvanın kalanını <pad> ile besle. Dolgular örneklenmez, çıktıya eklenmez.
5. Birim dolduysa: Encoder 2 + Decoder 2'yi bir adım ilerlet.
   Blok dolduysa (6 birim; sabit modda 4): global transformer'ı bir adım ilerlet (KV önbelleğine
   1 blok eklenir).
6. <eos> ya da <|end|> gelene veya üst sınıra ulaşana kadar 3'e dön.
```

## Uygulama notları

- `Generator.prefill` istemi paralel işler; `next_logits` ve `feed` her bayt için sırayla çağrılır.
  `feed`, bloğu kapatan bir bayttan sonra dolguları kendisi besler (`feed_batch` dizi başına ayrı).
- Blok düzeni modelin ayarından gelir (`Generator.layout = model.cfg.layout`); kelime sınırlı ve
  sabit bloklu checkpoint'ler aynı kodla çalışır.
- Doğruluk testi: önbellekli üretimin logit'leri, eğitimdeki düzene dizilmiş dizinin önbelleksiz
  tam forward'ıyla dolgular dahil her pozisyonda aynıdır (`tests/inference/test_cache.py`, iki blok
  modunda 14 farklı ön doldurma uzunluğu ve toplu üretim).
- `ChatSession` geçmişi tutar ve bağlam dolarsa en eski mesajları çıkarır.

## Optimizasyonlar

### 1. KV önbelleği (global transformer)

- Her katmanın anahtar ve değer tensörleri saklanır; yeni blok gelince yalnızca o blok hesaplanır.
- **Boyut:** 24 katman × 2 (K, V) × 4 KV head × 64 × 1.024 blok × 2 bayt (fp16) ≈ **25 MB**
  (tam bağlam, tek dizi; iki blok modunda aynı). GQA sayesinde 16 yerine 4 KV head tutulur.
  Kelime sınırlı bloklarda bu önbellek ~20.500, sabit bloklarda 16.384 metin baytını kapsar.
- Standart bir 4K tokenlik transformer'a göre ~4 kat küçük: KV yalnızca blok başına tutulur.
- Önbellek önceden ayrılır (statik boyut); her adımda yeniden bellek ayırma yapılmaz.

### 2. Konvolüsyon durum önbelleği (yerel katmanlar)

- Nedensel konvolüsyonlar yalnızca son `k−1` girdiyi görür. Her katman için bu kısa geçmiş
  tutulur (çekirdek 7 → son 6 bayt, çekirdek 5 → son 4 birim).
- Yeni bayt geldiğinde katman başına yalnızca **tek bir pozisyon** hesaplanır; tüm dizi baştan
  işlenmez. Ayrıca yerel decoder'da `summary_slots` (blokta bir) ve `unit_slots` (4 konumda bir)
  önceden projekte edilip önbelleklenir; tekil bayt adımlarında gereksiz projeksiyon matris çarpımı
  yapılmaz. Toplam durum birkaç yüz KB.

### 3. Ön doldurma ve üretim ayrımı

- **Ön doldurma:** İstem bir kerede, paralel işlenir (eğitimdeki gibi).
- **Üretim:** Bayt bayt; yalnızca önbellekler güncellenir.
- Sohbette her mesaj blok sınırında başladığı için ön doldurma her zaman tam bloklarla biter.

### 4. Akışlı UTF-8 çözme

- Model baytları tek tek üretir; Türkçe harfler 2 bayttır. Yarım bir karakter ekrana yazılmaz:
  artımlı bir UTF-8 çözücü (`codecs.getincrementaldecoder`) tam karakter oluşunca çıktı verir.
- Geçersiz bayt dizilerinde `errors="replace"`.
- İsteğe bağlı: örnekleme sırasında geçersiz UTF-8 baytlarını maskeleme (ör. tek başına devam
  baytı), böylece çıktı her zaman geçerli metin olur.

### 5. Hassasiyet ve niceleme (quantization)

| Biçim | Ağırlık boyutu | Not |
|---|---:|---|
| fp32 | ~1,2 GB | Referans |
| bf16 / fp16 | ~600 MB | GPU'da varsayılan; `.safetensors` dışa aktarma bf16 destekler (CPU'da otomatik fp32) |
| int8 (ağırlık) | ~300 MB | CPU için gerçek int8: `dynamic_int8` (varsa `torchao`, yoksa `torch.ao.quantization`) |
| int4 (ağırlık) | ~160 MB | Gerçek paketli int4 (`Int4Linear` / `quantize_int4`, bayt başına 2 ağırlık, CPU ve GPU); `fake_quantize` yalnızca BPB ölçümü için durur |

- RMSNorm ve logit hesapları her zaman fp32.
- Bayt gömmesi (`embed`, 272 satır) nicelemeye girmez; bağımsız `lm_head` (`nn.Linear`) tüm doğrusal katmanlarla birlikte niceleme destekler.
- Uzun bağlam uzatması için `RotaryEmbedding`, `rope_scale > 1.0` verildiğinde YaRN (NTK-by-parts + `mscale`) destekler.

### 6. Derleme ve CUDA graphs

- `Generator.compile()` (CLI'da `--compile`): adım adım yerel decoder/encoder yollarını `torch.compile` ile derler (CUDA'da `mode="reduce-overhead"` ile CUDA graph, CPU'da `mode="default"`).
- Statik önbellek boyutları CUDA graph için uygundur (bkz. 1).

### 7. Toplu üretim (batching)

- `Generator.prefill_batch`, `next_logits_batch`, `feed_batch`, `generate_ids_batch` ve `complete_batch` ile farklı uzunluktaki birden çok istem aynı anda üretilebilir.
- Her dizi kendi gerçek konumunu ve KV önbellek uzunluğunu koruduğu için toplu üretim çıktısı tekli üretimle birebir aynıdır (`tests/inference/test_cache.py`).
- `generate.py --prompt-file` toplu üretim için `--batch-size` seçeneğini destekler.

### 8. Örnekleme

| Ayar | Varsayılan | Not |
|---|---:|---|
| `sicaklik` | 0,7 | 0 = açgözlü (greedy) |
| `top_p` | 0,9 | Çekirdek örnekleme |
| `top_k` | 0 (kapalı) | 272'lik sözlükte genelde gerekmez |
| `tekrar_cezasi` | 1,1 | Son ~256 bayta uygulanır (dolgular sayılmaz); bayt düzeyinde düşük tutulmalı |
| `en_fazla` | 512 bayt | Üst sınır |
| Durma | `<eos>`, `<\|end\|>` | Sohbette `<\|end\|>` |

### Gelecek optimizasyonlar (ertelendi)

- **Spekülatif çoklu bayt çözme:** Eğitim tarafındaki 1 adımlık `MTPModule` başlığı (`v0.8.31`)
  kodda var ama `v0.8.33`'ten beri varsayılan kapalı (`mtp_depth = 0`); çıkarımda birden çok baytı tek adımda önerip doğrulayan spekülatif döngü ileriki bir
  güncellemeye bırakıldı.
- **Bağlam kaydırma:** Bağlamı (1.024 blok: kelime sınırlı bloklarda ~20K, sabit bloklarda 16K
  bayt) aşan sohbetlerde en eski blokları KV önbelleğinden atmak.

## Beklenen performans (tahmin)

| Ortam | Üretim hızı | Not |
|---|---:|---|
| T4, fp16, CUDA graph | ~300–600 bayt/s | ~50–90 kelime/s |
| CPU, int8 | ~50–150 bayt/s | ~8–25 kelime/s |

Gerçek sayılar [degerlendirme.md](degerlendirme.md)'deki hız ölçümleriyle raporlanır.

## Modül yapısı

```
src/mozaik/inference/
├── cache.py          # KV önbelleği ve konvolüsyon durum önbelleği (statik boyutlu)
├── sampling.py       # sıcaklık, top-p, top-k, tekrar cezası, UTF-8 maskesi
├── utf8_decoder.py   # artımlı UTF-8 çözme
├── generator.py      # Generator: yükleme, ön doldurma, adım adım üretim, akış
├── chat.py           # sohbet şablonu, çok turlu konuşma
└── quantization.py   # int8 / int4 ağırlık niceleme
```

```
tests/inference/
├── test_cache.py          # önbellekli üretim = önbelleksiz forward (aynı logit'ler)
├── test_sampling.py       # sıcaklık 0'da belirlenimci çıktı
└── test_utf8_decoder.py   # yarım UTF-8 karakterleri doğru birleşir
```
