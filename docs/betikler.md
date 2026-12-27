# Betikler

Mozaik, `scripts/` klasöründeki komut satırı betikleriyle çalıştırılır. Betikler yalnızca
`mozaik` paketini çağıran ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır ve test edilir.

## Genel akış

```
veri_hazirla.py  →  egit.py --asama base  →  egit.py --asama sft  →  degerlendir.py  →  uret.py / sohbet.py
   (veri)             (ön eğitim)              (sohbet eğitimi)        (ölçüm)            (kullanım)
```

| Betik | Görev | Kod aşaması | Belge |
|---|---|---:|---|
| `veri_hazirla.py` | Veriyi indirir, temizler, bayt dosyalarına yazar | 2 | [veri.md](veri.md) |
| `egit.py` | Ön eğitim (base) ve sohbet eğitimi (SFT) | 4 | [egitim.md](egitim.md) |
| `uret.py` | Metin tamamlama | 5 | [cikarim.md](cikarim.md) |
| `sohbet.py` | Etkileşimli sohbet | 5 | [cikarim.md](cikarim.md) |
| `degerlendir.py` | BPB, testler, sohbet seti, rapor | 6 | [degerlendirme.md](degerlendirme.md) |

## Ortak kurallar

- Her betikte `--help` çalışır; ayarlar `argparse` ile komut satırından verilir.
- Uzun süren her işlem **tqdm** ile yüzde, miktar, hız ve **kalan süre** gösterir
  ([gelistirme.md](gelistirme.md#betikler-ve-ilerleme-göstergesi)).
- Varsayılan ayarlar belgelerdeki değerlerdir; komut satırından yalnızca değişenler verilir.
- Betikler kaldığı yerden devam edebilir: veri hazırlama tamamlanan kaynakları atlar, eğitim
  `--devam` ile son checkpoint'ten sürer.

### Ortak seçenekler

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--cihaz` | `cuda` (yoksa `cpu`) | Çalışılacak cihaz |
| `--tohum` | `42` | Rastgelelik tohumu; sonuçlar tekrarlanabilir |
| `--sessiz` | kapalı | İlerleme çubuğu yerine aralıklı tek satır kayıt (dosyaya yönlendirmede otomatik) |
| `--kayit` | — | Kayıtların yazılacağı dosya |

## `veri_hazirla.py`

Kaynakları akışla okur, temizler ve `uint8` bayt dosyalarına + `uint64` dizin dosyalarına yazar.

```bash
# Pilot verisi (~2 GB, aynı karışım)
python scripts/veri_hazirla.py --hedef pilot --cikti veri/pilot/

# Tam veri (~24,4 GB benzersiz)
python scripts/veri_hazirla.py --hedef tam --cikti veri/tam/

# Yalnızca bazı kaynaklar
python scripts/veri_hazirla.py --hedef tam --kaynaklar fineweb2_hq_tr,havadis --cikti veri/tam/

# SFT verisi
python scripts/veri_hazirla.py --hedef sft --cikti veri/sft/
```

| Seçenek | Anlamı |
|---|---|
| `--hedef` | `pilot`, `tam` ya da `sft` (boyutlar ve kaynaklar [veri.md](veri.md)'den) |
| `--kaynaklar` | Virgülle ayrılmış kaynak adları; boşsa hepsi |
| `--cikti` | Çıktı klasörü |
| `--isci` | Paralel süreç sayısı (temizlik ve tekrar ayıklama) |

**Çıktı:**

```
veri/tam/
├── fineweb2_hq_tr.bin       # uint8 baytlar
├── fineweb2_hq_tr.idx       # uint64 belge sınırları
├── ...
├── dogrulama/               # her kaynaktan ~1 MB
└── rapor.json               # kaynak başına belge, bayt, elenen oranı
```

İlerleme: dış çubuk kaynakları, iç çubuk hedef bayt sayısına göre baytları sayar.

## `egit.py`

Ön eğitim ve SFT. Tek GPU'da `python`, çok GPU'da `torchrun` ile çalışır.

```bash
# Pilot (tek T4)
python scripts/egit.py --asama base --model mozaik-20m --veri veri/pilot/ --cikti checkpoints/pilot/

# Öğrenme oranı denemesi (pilot)
python scripts/egit.py --asama base --model mozaik-20m --veri veri/pilot/ --lr 3e-3 --adim 2000 --cikti checkpoints/lr-3e-3/

# Ön eğitim (15 T4, ör. 4 makine)
torchrun --nnodes=4 --nproc_per_node=4 --rdzv_endpoint=<ana_makine>:29500 \
    scripts/egit.py --asama base --model mozaik-300m --veri veri/tam/ --cikti checkpoints/base/

# Sohbet eğitimi
torchrun ... scripts/egit.py --asama sft --model mozaik-300m \
    --baslangic checkpoints/base/mozaik-300m-base.pt --veri veri/sft/ --cikti checkpoints/sft/

# Kaldığı yerden devam
python scripts/egit.py ... --devam checkpoints/base/son.pt
```

| Seçenek | Anlamı |
|---|---|
| `--asama` | `base` ya da `sft` |
| `--model` | `mozaik-20m` ya da `mozaik-300m` (hazır yapılandırmalar) |
| `--veri` / `--cikti` | Veri ve checkpoint klasörü |
| `--baslangic` | SFT için başlangıç checkpoint'i |
| `--devam` | Yarıda kalan eğitimi sürdürmek için checkpoint |
| `--lr`, `--adim`, `--mikro-batch`, `--biriktirme` | Varsayılanları ezmek için |
| `--ornek-araligi` | Ara örnek çıktı sıklığı (varsayılan: pilot 250, base 1.000, SFT 200 adım) |
| `--gradient-checkpointing` | Bayt düzeyinde bellek tasarrufu |

**Çıktı:**

```
checkpoints/base/
├── adim_001000.pt ...        # her 30 dakikada ve aşama sonunda
├── son.pt                    # devam için en son checkpoint
├── mozaik-300m-base.pt       # eğitim sonu
├── ornekler.jsonl            # ara örnek çıktılar (adım, istem, çıktı)
└── kayit.jsonl               # kayıp, BPB, öğrenme oranı, hız
```

Ekranda: ilerleme çubuğu (adım, kayıp, öğrenme oranı, kalan süre) ve aralıklı örnek çıktılar.

## `uret.py`

Metin tamamlama; base model için.

```bash
python scripts/uret.py --checkpoint checkpoints/base/mozaik-300m-base.pt \
    --istem "Bir varmış bir yokmuş," --en-fazla 300 --sicaklik 0.8

# Dosyadaki istemler, toplu üretim
python scripts/uret.py --checkpoint ... --istem-dosyasi istemler.txt --cikti uretimler.jsonl
```

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--istem` / `--istem-dosyasi` | — | Tek istem ya da satır başına bir istem |
| `--en-fazla` | 512 | Üretilecek en fazla bayt |
| `--sicaklik`, `--top-p`, `--top-k`, `--tekrar-cezasi` | 0,7 / 0,9 / 0 / 1,1 | Örnekleme ([cikarim.md](cikarim.md#8-örnekleme)) |
| `--hassasiyet` | `fp16` | `fp32`, `fp16`, `int8`, `int4` |
| `--derle` | açık | `torch.compile` + CUDA graphs |

Çıktı akışlı yazılır (UTF-8 karakterleri yarım görünmez); sonunda bayt/saniye raporlanır.

## `sohbet.py`

Etkileşimli sohbet; SFT model için.

```bash
python scripts/sohbet.py --checkpoint checkpoints/sft/mozaik-300m-sohbet.pt
```

```
Sen: Merhaba! Bana kısa bir masal anlatır mısın?
Mozaik: Bir varmış bir yokmuş, ...
Sen: /temizle
```

| Komut | Anlamı |
|---|---|
| `/temizle` | Konuşmayı sıfırla |
| `/sistem <metin>` | Sistem mesajını değiştir |
| `/ayar sicaklik=0.5` | Örnekleme ayarını değiştir |
| `/kaydet <dosya>` | Konuşmayı JSON olarak kaydet |
| `/cik` | Çık |

Bağlam 16.384 baytı aşarsa en eski mesajlar konuşmadan çıkarılır.

## `degerlendir.py`

```bash
python scripts/degerlendir.py bpb     --checkpoint ... --veri veri/tam/dogrulama/
python scripts/degerlendir.py testler --checkpoint ... --testler arc_tr,hellaswag_tr,piqa_tr,belebele
python scripts/degerlendir.py sohbet  --checkpoint checkpoints/sft/mozaik-300m-sohbet.pt
python scripts/degerlendir.py hepsi   --checkpoint ... --rapor raporlar/mozaik-300m.md
```

| Alt komut | Çıktı |
|---|---|
| `bpb` | Dil ve kaynak bazında BPB tablosu |
| `testler` | Doğruluk ve rastgele tahmin seviyesi |
| `sohbet` | `degerlendirme/sohbet/<checkpoint>.jsonl` |
| `hepsi` | Hepsini çalıştırır, `raporlar/` altına Markdown rapor yazar |

Ayrıntılar: [degerlendirme.md](degerlendirme.md).

## Yeni betik eklerken

1. Mantığı `src/mozaik/<alan>/` altına yaz ve test et; betik yalnızca argümanları okuyup paketi çağırır.
2. `--help`, ortak seçenekler ve tqdm ilerlemesi zorunlu.
3. Bu belgeye ve `scripts/README.md`'ye ekle.
