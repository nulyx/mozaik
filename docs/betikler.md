# Betikler

Mozaik, `scripts/` klasöründeki komut satırı betikleriyle çalıştırılır. Pilot eğitimi ve çıkarım
denemeleri için Colab notebook'ları da vardır: [notebooklar.md](notebooklar.md). Betikler yalnızca
`mozaik` paketini çağıran ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır ve test edilir.

## Genel akış

```
prepare_data.py  →  train.py --stage base  →  train.py --stage sft  →  evaluate.py  →  generate.py / chat.py
   (veri)             (ön eğitim)              (sohbet eğitimi)        (ölçüm)            (kullanım)
```

| Betik | Görev | Kod aşaması | Belge |
|---|---|---:|---|
| `prepare_data.py` | Veriyi indirir, temizler, bayt dosyalarına yazar | 2 | [veri.md](veri.md) |
| `train.py` | Ön eğitim (base) ve sohbet eğitimi (SFT) | 4 | [egitim.md](egitim.md) |
| `generate.py` | Metin tamamlama | 5 | [cikarim.md](cikarim.md) |
| `chat.py` | Etkileşimli sohbet | 5 | [cikarim.md](cikarim.md) |
| `evaluate.py` | BPB, testler, sohbet seti, rapor | 6 | [degerlendirme.md](degerlendirme.md) |

## Ortak kurallar

- Her betikte `--help` çalışır; ayarlar `argparse` ile komut satırından verilir.
- Uzun süren her işlem **tqdm** ile yüzde, miktar, hız ve **kalan süre** gösterir
  ([gelistirme.md](gelistirme.md#betikler-ve-ilerleme-göstergesi)).
- Varsayılan ayarlar belgelerdeki değerlerdir; komut satırından yalnızca değişenler verilir.
- Betikler kaldığı yerden devam edebilir: veri hazırlama tamamlanan kaynakları atlar, eğitim
  `--resume` ile son checkpoint'ten sürer.

### Ortak seçenekler

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--device` | `auto` (CUDA varsa GPU, yoksa CPU) | Çalışılacak cihaz |
| `--seed` | `42` | Rastgelelik tohumu; sonuçlar tekrarlanabilir |
| `--quiet` | kapalı | İlerleme çubuklarını kapatır |

## `prepare_data.py`

Kaynakları akışla okur, temizler ve `uint8` bayt dosyalarına + `uint64` dizin dosyalarına yazar.

```bash
# Pilot data (~2 GB, same mix)
python scripts/prepare_data.py --target pilot --out data/pilot/

# Full data (~24.4 GB unique)
python scripts/prepare_data.py --target full --out data/full/

# Selected sources only
python scripts/prepare_data.py --target full --sources fineweb2_hq_tr,havadis --out data/full/

# SFT data
python scripts/prepare_data.py --target sft --out data/sft/
```

| Seçenek | Anlamı |
|---|---|
| `--target` | `pilot`, `full` ya da `sft` (boyutlar ve kaynaklar [veri.md](veri.md)'den) |
| `--sources` | Virgülle ayrılmış kaynak adları; boşsa hepsi |
| `--out` | Çıktı klasörü |
| `--validation-bytes` | Kaynak başına ayrılan doğrulama metni (varsayılan 1 MB) |
| `--no-near-dedup` | Yalnızca tam tekrar ayıklama (daha hızlı, daha az bellek) |
| `--identity-count` | SFT için üretilecek kimlik konuşması sayısı (varsayılan 1.500) |

**Çıktı:**

```
data/full/
├── fineweb2_hq_tr.bin       # uint8 baytlar
├── fineweb2_hq_tr.idx       # uint64 belge sınırları
├── ...
├── validation/              # her kaynaktan ~1 MB
└── report.json               # kaynak başına belge, bayt, elenen oranı
```

İlerleme: dış çubuk kaynakları, iç çubuk hedef bayt sayısına göre baytları sayar.

## `train.py`

Ön eğitim ve SFT. Tek GPU'da `python`, çok GPU'da `torchrun` ile çalışır.

```bash
# Pilot (single T4)
python scripts/train.py --stage base --model mozaik-20m --data data/pilot/ --out checkpoints/pilot/

# Learning-rate sweep (pilot)
python scripts/train.py --stage base --model mozaik-20m --data data/pilot/ --lr 3e-3 --steps 2000 --out checkpoints/lr-3e-3/

# Pretraining (15 T4, e.g. 4 nodes)
torchrun --nnodes=4 --nproc_per_node=4 --rdzv_endpoint=<ana_makine>:29500 \
    scripts/train.py --stage base --model mozaik-300m --data data/full/ --out checkpoints/base/

# Chat fine-tuning (SFT)
torchrun ... scripts/train.py --stage sft --model mozaik-300m \
    --init checkpoints/base/mozaik-300m-base.pt --data data/sft/ --out checkpoints/sft/

# Resume from checkpoint
python scripts/train.py ... --resume checkpoints/base/last.pt
```

| Seçenek | Anlamı |
|---|---|
| `--stage` | `base` ya da `sft` |
| `--model` | `mozaik-20m`, `mozaik-300m` ya da `mozaik-tiny` (testler) |
| `--data` / `--out` | Veri ve checkpoint klasörü |
| `--init` | SFT için başlangıç checkpoint'i |
| `--resume` | Yarıda kalan eğitimi sürdürmek için checkpoint ya da `auto` (çıktı klasöründeki en son) |
| `--steps` | Optimizer adımı (base için zorunlu; SFT'de turdan hesaplanır) |
| `--epochs` | SFT tur sayısı (varsayılan 3) |
| `--lr`, `--warmup`, `--seq-len`, `--micro-batch`, `--grad-accum` | Varsayılanları ezmek için |
| `--eval-every` | Doğrulama BPB sıklığı |
| `--precision` | `auto` (L4/A100: bf16, T4: fp16, CPU: fp32), `fp32`, `fp16`, `bf16` |
| `--compile` | `torch.compile` ile eğitim |
| `--sample-every` | Ara örnek çıktı sıklığı (varsayılan: pilot 250, base 1.000, SFT 200 adım) |
| `--gradient-checkpointing` | Bayt düzeyinde bellek tasarrufu |

**Çıktı:**

```
checkpoints/base/
├── step_001000.pt ...        # her 30 dakikada ve aşama sonunda
├── last.pt                    # devam için en son checkpoint
├── mozaik-300m-base.pt       # eğitim sonu
├── samples.jsonl            # ara örnek çıktılar (adım, istem, çıktı)
└── log.jsonl               # kayıp, BPB, öğrenme oranı, hız
```

Ekranda: ilerleme çubuğu (adım, kayıp, öğrenme oranı, kalan süre) ve aralıklı örnek çıktılar.

## `generate.py`

Metin tamamlama; base model için.

```bash
python scripts/generate.py --checkpoint checkpoints/base/mozaik-300m-base.pt \
    --prompt "Bir varmış bir yokmuş," --max-bytes 300 --temperature 0.8

# Prompts from file, batched generation
python scripts/generate.py --checkpoint ... --prompt-file prompts.txt --out generations.jsonl
```

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--prompt` / `--prompt-file` | — | Tek istem ya da satır başına bir istem |
| `--max-bytes` | 512 | Üretilecek en fazla bayt |
| `--temperature`, `--top-p`, `--top-k`, `--repetition-penalty` | 0,7 / 0,9 / 0 / 1,1 | Örnekleme ([cikarim.md](cikarim.md#8-örnekleme)) |
| `--precision` | `auto` | `fp32`, `fp16`, `bf16`, `int8` (yalnızca CPU) |
| `--device`, `--seed` | `auto`, `42` | Ortak seçenekler |
| `--out` | — | `--prompt-file` sonuçlarının JSONL dosyası |

Çıktı akışlı yazılır (UTF-8 karakterleri yarım görünmez); sonunda bayt/saniye raporlanır.

## `chat.py`

Etkileşimli sohbet; SFT model için.

```bash
python scripts/chat.py --checkpoint checkpoints/sft/mozaik-300m-chat.pt
```

```
Sen: Merhaba! Bana kısa bir masal anlatır mısın?
Mozaik: Bir varmış bir yokmuş, ...
Sen: /clear
```

| Komut | Anlamı |
|---|---|
| `/clear` | Konuşmayı sıfırla |
| `/system <metin>` | Sistem mesajını değiştir |
| `/set temperature=0.5` | Örnekleme ayarını değiştir |
| `/save <dosya>` | Konuşmayı JSON olarak kaydet |
| `/quit` | Çık |

Bağlam 16.384 baytı aşarsa en eski mesajlar konuşmadan çıkarılır.

## `evaluate.py`

```bash
python scripts/evaluate.py bpb   --checkpoint ... --data data/full/
python scripts/evaluate.py tasks --checkpoint ... --tasks arc_tr,hellaswag_tr,piqa_tr,belebele_tr,belebele_en --limit 500
python scripts/evaluate.py chat  --checkpoint checkpoints/sft/mozaik-300m-chat.pt
python scripts/evaluate.py speed --checkpoint ...
python scripts/evaluate.py all   --checkpoint ... --data data/full/ --report reports/mozaik-300m.md
```

| Alt komut | Çıktı |
|---|---|
| `bpb` | Dil ve kaynak bazında BPB tablosu |
| `tasks` | Doğruluk ve rastgele tahmin seviyesi |
| `chat` | `eval_outputs/chat_<checkpoint>.jsonl` (50 soru) |
| `speed` | Bayt/saniye, ilk bayta kadar süre, bellek |
| `all` | Hepsini çalıştırır; `--report` verilirse Markdown rapor yazar |

Diğer seçenekler: `--limit` (test başına en fazla soru), `--chat-model` (testleri sohbet şablonuyla puanla),
`--seq-len`, `--batch-size`, `--precision`, `--out` (JSON çıktıları, varsayılan `eval_outputs/`).

Ayrıntılar: [degerlendirme.md](degerlendirme.md).

## Test

`tests/test_scripts.py` bütün betikleri küçük bir sahte veriyle, `mozaik-tiny` modeliyle CPU'da uçtan uca
çalıştırır: base eğitimi → üretim → BPB → SFT → sohbet → hız ve rapor.

Betikler paket kurulmadan da çalışır (`src/` yolunu kendileri ekler); yine de `pip install -e .` önerilir.

## Yeni betik eklerken

1. Mantığı `src/mozaik/<alan>/` altına yaz ve test et; betik yalnızca argümanları okuyup paketi çağırır.
2. `--help`, ortak seçenekler ve tqdm ilerlemesi zorunlu.
3. Bu belgeye ve `scripts/README.md`'ye ekle.
