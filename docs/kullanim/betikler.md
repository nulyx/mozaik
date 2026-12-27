# Betikler

Mozaik, `scripts/` klasöründeki komut satırı betikleriyle çalıştırılır. Betikler görevlerine göre
klasörlere ayrılmıştır. Betikler yalnızca
`mozaik` paketini çağıran ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır ve test edilir.

## Genel akış

```
data/prepare_data.py → train/train.py --stage base → train/train.py --stage sft → eval/evaluate.py → inference/
      (veri)                 (ön eğitim)                  (sohbet eğitimi)            (ölçüm)          (kullanım)
```

```
scripts/
├── data/        prepare_data.py
├── train/       train.py
├── pilot/       train_pilot.py, lr_sweep.py, evaluate_pilot.py
├── eval/        evaluate.py
└── inference/   generate.py, chat.py, benchmark.py
```

| Betik | Görev | Kod aşaması | Belge |
|---|---|---:|---|
| `data/prepare_data.py` | Veriyi indirir, temizler, bayt dosyalarına yazar | 2 | [veri.md](../tasarim/veri.md) |
| `train/train.py` | Ön eğitim (base) ve sohbet eğitimi (SFT) | 4 | [egitim.md](../egitim/egitim.md) |
| `pilot/train_pilot.py` | Pilot eğitimi; batch ve adım sayısı otomatik | 7 | [pilot.md](../egitim/pilot.md) |
| `pilot/lr_sweep.py` | Öğrenme oranı denemesi | 7 | [pilot.md](../egitim/pilot.md) |
| `pilot/evaluate_pilot.py` | Pilot değerlendirmesi ve raporu | 7 | [pilot.md](../egitim/pilot.md) |
| `eval/evaluate.py` | BPB, testler, sohbet seti, hız, rapor | 6 | [degerlendirme.md](degerlendirme.md) |
| `inference/generate.py` | Metin tamamlama | 5 | [cikarim.md](cikarim.md) |
| `inference/chat.py` | Etkileşimli sohbet | 5 | [cikarim.md](cikarim.md) |
| `inference/benchmark.py` | Hassasiyetlere göre hız ve bellek | 5 | [cikarim.md](cikarim.md) |

## Ortak kurallar

- Her betikte `--help` çalışır; ayarlar `argparse` ile komut satırından verilir.
- Uzun süren her işlem **tqdm** ile yüzde, miktar, hız ve **kalan süre** gösterir
  ([gelistirme.md](../gelistirme/gelistirme.md#betikler-ve-ilerleme-göstergesi)).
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
python scripts/data/prepare_data.py --target pilot --out data/pilot/

# Full data (~24.4 GB unique)
python scripts/data/prepare_data.py --target full --out data/full/

# Selected sources only
python scripts/data/prepare_data.py --target full --sources fineweb2_hq_tr,havadis --out data/full/

# SFT data
python scripts/data/prepare_data.py --target sft --out data/sft/
```

| Seçenek | Anlamı |
|---|---|
| `--target` | `pilot`, `full` ya da `sft` (boyutlar ve kaynaklar [veri.md](../tasarim/veri.md)'den) |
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
python scripts/train/train.py --stage base --model mozaik-20m --data data/pilot/ --out checkpoints/pilot/

# Learning-rate sweep (pilot)
python scripts/train/train.py --stage base --model mozaik-20m --data data/pilot/ --lr 3e-3 --steps 2000 --out checkpoints/lr-3e-3/

# Pretraining (15 T4, e.g. 4 nodes)
torchrun --nnodes=4 --nproc_per_node=4 --rdzv_endpoint=<ana_makine>:29500 \
    scripts/train/train.py --stage base --model mozaik-300m --data data/full/ --out checkpoints/base/

# Chat fine-tuning (SFT)
torchrun ... scripts/train/train.py --stage sft --model mozaik-300m \
    --init checkpoints/base/mozaik-300m-base.pt --data data/sft/ --out checkpoints/sft/

# Resume from checkpoint
python scripts/train/train.py ... --resume checkpoints/base/last.pt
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
python scripts/inference/generate.py --checkpoint checkpoints/base/mozaik-300m-base.pt \
    --prompt "Bir varmış bir yokmuş," --max-bytes 300 --temperature 0.8

# Prompts from file, batched generation
python scripts/inference/generate.py --checkpoint ... --prompt-file prompts.txt --out generations.jsonl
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
python scripts/inference/chat.py --checkpoint checkpoints/sft/mozaik-300m-chat.pt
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
python scripts/eval/evaluate.py bpb   --checkpoint ... --data data/full/
python scripts/eval/evaluate.py tasks --checkpoint ... --tasks arc_tr,hellaswag_tr,piqa_tr,belebele_tr,belebele_en --limit 500
python scripts/eval/evaluate.py chat  --checkpoint checkpoints/sft/mozaik-300m-chat.pt
python scripts/eval/evaluate.py speed --checkpoint ...
python scripts/eval/evaluate.py all   --checkpoint ... --data data/full/ --report reports/mozaik-300m.md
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

## Pilot betikleri

```bash
python scripts/pilot/lr_sweep.py --data data/pilot --lrs 7.5e-4,1.5e-3,3e-3 --steps 2000
python scripts/pilot/train_pilot.py --data data/pilot --out checkpoints/pilot --lr 1.5e-3
python scripts/pilot/evaluate_pilot.py --checkpoint checkpoints/pilot/mozaik-20m-base.pt --data data/pilot
```

| Seçenek | Betik | Anlamı |
|---|---|---|
| `--micro-batch`, `--grad-accum` | `train_pilot.py` | Varsayılan GPU'ya göre: L4 8 × 2, T4 4 × 4 (adım başına ~256 KB) |
| `--steps` | `train_pilot.py` | Varsayılan: `report.json`'daki `seen_bytes`'tan hesaplanır |
| `--ckpt-minutes` | `train_pilot.py` | Checkpoint aralığı (varsayılan 15 dakika) |
| `--no-resume` | `train_pilot.py` | Var olan checkpoint'ten devam etmeden baştan başla |
| `--lrs`, `--steps`, `--warmup` | `lr_sweep.py` | Denenecek oranlar ve deneme başına adım |
| `--tasks`, `--limit` | `evaluate_pilot.py` | Testler (boş bırakılırsa atlanır) ve test başına soru |
| `--report` | `evaluate_pilot.py` | Rapor yolu (varsayılan `reports/mozaik-20m.md`) |

Çıktılar: `checkpoints/pilot/` (checkpoint'ler, `log.jsonl`, `samples.jsonl`, `curves.png`),
`checkpoints/lr_sweep/lr_sweep.md`, `reports/mozaik-20m.md` ve aynı adlı `.json`.
Testler indirilemezse değerlendirme onları atlayıp raporu yine yazar.

## `inference/benchmark.py`

```bash
python scripts/inference/benchmark.py --checkpoint checkpoints/pilot/mozaik-20m-base.pt --precisions fp32,auto,int8
```

GPU'da fp32 ve fp16/bf16 (`auto`), CPU'da float32 ve int8 için bayt/saniye, ilk bayta kadar süre,
önbellek ve ağırlık belleğini Markdown tablosu olarak yazar.

## Test

`tests/test_scripts.py` bütün betikleri küçük bir sahte veriyle, `mozaik-tiny` modeliyle CPU'da uçtan uca
çalıştırır: base eğitimi → üretim → BPB → SFT → sohbet → hız ve rapor.

Betikler paket kurulmadan da çalışır (`src/` yolunu kendileri ekler); yine de `pip install -e .` önerilir.

## Yeni betik eklerken

1. Mantığı `src/mozaik/<alan>/` altına yaz ve test et; betik yalnızca argümanları okuyup paketi çağırır.
2. `--help`, ortak seçenekler ve tqdm ilerlemesi zorunlu.
3. Bu belgeye ve `scripts/README.md`'ye ekle.
