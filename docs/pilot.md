# Pilot: Mozaik-20M

Mozaik-300M'yi eğitmeden önce, aynı mimarinin **küçük bir kopyası** uçtan uca eğitilir.
Pilot başka modellerle karşılaştırılmaz; tek sorusu şudur: **bayt + 16× tasarımı çalışıyor mu,
ve 300M için her şey hazır mı?**

## Amaçlar

1. **Kodu doğrulamak:** Veri hattı, model, eğitim döngüsü, checkpoint, değerlendirme ve çıkarım
   ilk kez birlikte çalışır.
2. **Nedenselliği kanıtlamak:** Model geleceği görmüyor olmalı; kayıp "fazla iyi" düşmemeli.
3. **Öğrendiğini görmek:** Kayıp ve BPB düzgün düşmeli, ara örnek çıktılar adım adım anlamlılaşmalı.
4. **Ayarları belirlemek:** Öğrenme oranı, batch, bellek ve hız ölçümleri 300M'ye taşınır.

## Model

Ana modelle aynı yapı, daha küçük boyutlar ([mimari.md](mimari.md#yapılandırmalar)):

| Ayar | Mozaik-20M | Mozaik-300M |
|---|---:|---:|
| Bağlam | 16.384 bayt → 1.024 blok | aynı |
| Sıkıştırma | 4 × 4 = 16× | aynı |
| Bayt / birim / global boyut | 192 / 320 / 512 | 384 / 640 / 1.024 |
| Global katman | 6 | 24 |
| Parametre | **22,73M** | 294,90M |
| Bayt başına işlem | ~3,4M | ~27,2M |

## Veri

| | Değer |
|---|---|
| Miktar | **~2 GB** (parametre başına ~90 bayt; ana modelle aynı oran) |
| Karışım | Ana karışımla aynı oranlar: %50 TR, %50 EN, aynı kaynaklar ([veri.md](veri.md)) |
| Tekrar | Yok; her bayt bir kez görülür |
| Doğrulama | Her kaynaktan ayrılmış ~1 MB, ana modelle **aynı** doğrulama kümeleri |

Aynı oranın kullanılması, pilot sonuçlarının 300M için yol gösterici olmasını sağlar. Pilot verisi
tam verinin bir alt kümesidir; tam veri hazırlanırken yeniden kullanılır.

## Eğitim ayarları

| Ayar | Değer |
|---|---|
| Donanım | **Google Colab, tek T4 ya da L4** |
| Mikro batch | T4: 4 dizi · L4: 6–8 dizi (× 16.384 bayt) |
| Gradyan biriktirme | Global batch ~256K bayt olacak şekilde (T4: 4 adım) |
| Global batch | ~256K bayt |
| Adım sayısı | ~8 bin |
| Optimizer | AdamW (β₁ 0,9, β₂ 0,95), ağırlık azaltma 0,1 |
| Öğrenme oranı | Tepe 1,5e-3 (küçük model daha yüksek oran kaldırır) |
| Program | WSD: 300 adım ısınma → sabit → son %20'de azalma |
| Hassasiyet | T4: fp16 + GradScaler · L4: bf16; `torch.compile` |
| Checkpoint | Her 1.000 adımda ve 15 dakikada bir, Google Drive'a |
| Süre | T4: ~45–60 dakika · L4: ~25–35 dakika |

**Pilot eğitimi Colab notebook'larında yapılır** ([notebooklar.md](notebooklar.md)):

| Notebook | Görev |
|---|---|
| `01_pilot_data.ipynb` | ~2 GB pilot verisini hazırlar, Drive'a yazar |
| `02_pilot_train.ipynb` | Mozaik-20M'i eğitir, ara örnek çıktıları gösterir |
| `03_pilot_lr_sweep.ipynb` | Öğrenme oranı denemesi |
| `04_pilot_eval.ipynb` | BPB, örnek üretim, kontrol listesi |

Notebook'lar yalnızca paketi çağırır; aynı eğitim betikle de çalıştırılabilir:

```bash
python scripts/train.py --stage base --model mozaik-20m --data data/pilot/ --out checkpoints/pilot/
```

## Ara örnek çıktılar

Pilot eğitiminde de model **her 250 adımda** örnek metin üretir; ana eğitimle aynı sabit istemler
ve aynı tohum kullanılır ([egitim.md](egitim.md#3-ara-örnek-çıktılar)):

```
"Türkiye'nin en kalabalık şehri"   "The history of mathematics"
"Bir varmış bir yokmuş,"           "Once upon a time,"
```

- Sıcaklık 0,8, top-p 0,95, en fazla 256 bayt.
- Notebook'ta hücre çıktısında (terminalde `tqdm.write` ile) gösterilir ve `checkpoints/pilot/samples.jsonl`
  dosyasına yazılır.

Pilot küçük olduğu için örnekler şu sırayla gelişmeli; bu, modelin öğrendiğinin gözle görülen kanıtıdır:

| Aşama (yaklaşık) | Beklenen çıktı |
|---|---|
| İlk yüzlerce adım | Rastgele baytlar, bozuk karakterler |
| ~1.000 adım | Geçerli harfler, kelimeye benzeyen diziler, boşluklar |
| ~3.000 adım | Gerçek Türkçe ve İngilizce kelimeler; dil istemle uyumlu |
| ~8.000 adım | Kısa, dilbilgisi açısından çoğunlukla doğru cümleler; anlam zayıf |

## Kontrol listesi

Pilot ancak bunların hepsi sağlanınca başarılı sayılır:

- [ ] Tüm testler geçiyor (özellikle nedensellik ve önbellekli üretim = önbelleksiz forward)
- [ ] Eğitim kaybı düzgün düşüyor; ani çöküş ya da NaN yok
- [ ] Doğrulama BPB'si eğitim kaybıyla uyumlu düşüyor (kayıp düşüp BPB düşmüyorsa sızıntı ya da ezber şüphesi)
- [ ] Türkçe ve İngilizce BPB ayrı ayrı raporlanıyor
- [ ] Ara örnek çıktılar yukarıdaki sırayla gelişiyor; dil istemle uyumlu
- [ ] Checkpoint'ten devam etme aynı kayıp eğrisini sürdürüyor
- [ ] Çıkarım çalışıyor: `scripts/generate.py` metin üretiyor, Türkçe harfler bozulmuyor
- [ ] Ölçümler kaydedildi: T4 başına bayt/saniye, bellek, GradScaler davranışı

## Öğrenme oranı denemesi

Pilot ucuz olduğu için tepe öğrenme oranı üç değerle kısa (~2.000 adım) denenir:
**7,5e-4 · 1,5e-3 · 3e-3**. En iyi BPB'yi veren değer pilotun tamamında kullanılır ve 300M için
referans olur (büyük modellerde genelde daha düşük oran gerekir; 300M için başlangıç 6e-4).

## Pilottan sonra

| Sonuç | Karar |
|---|---|
| Kontrol listesi tamam | Tam veri hazırlanır, Mozaik-300M eğitimine geçilir |
| Kayıp düşüyor ama örnekler gelişmiyor | Veri hattı ve örnekleme kodu incelenir |
| BPB beklenmedik şekilde çok düşük | Nedensellik testi; sızıntı aranır |
| Bellek yetmiyor | Bayt düzeyinde gradient checkpointing açılır |

Sonuçlar (BPB eğrileri, örnek çıktılar, hız, bellek, seçilen öğrenme oranı) `DEVLOG.md`'ye ve
`reports/mozaik-20m.md` dosyasına yazılır.
