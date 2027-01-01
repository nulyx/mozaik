# Geliştirme Günlüğü

## 2026-12-27 — Proje başlangıcı

**Kararlar**
- Sıfırdan eğitim; hazır model ince ayarı yerine. Hedef CV ve hobi.
- Tokenizer hece tabanlı. Saf hece seçildi (hece + BPE değil).
- Bilinmeyen heceler harflere, bilinmeyen karakterler baytlara bölünecek.
- Mimari hiyerarşik: hece → nedensel CNN (8×) → global transformer → yerel decoder.
- Yerel decoder'da öğrenilen upsample yok; blok özeti doğrudan hece gömmelerine ekleniyor (MegaByte benzeri).
- Model boyutu ~300M (global ~270M, yerel ~20M). MoE yok.
- Bağlam: 8.192 hece = 1.024 blok.
- Ad: Seslem. Lisans: Apache 2.0.

**Neden**
- Hecenin dizi uzunluğu sorunu (kelime başına ~3,2 token) CNN sıkıştırmasıyla çözülüyor.
- Global transformer 8 hecede bir çalıştığı için ~300M kapasite, ~55M'lik bir modelin maliyetine eğitiliyor.
- Kısıt işlem değil veri; MoE bu yüzden ertelendi.

### Proje altyapısı (v0.1.0)
- `AGENTS.md`: commit/push, test/lint, sürümleme, belge ve modüler yapı kuralları.
- `pyproject.toml`: paket `seslem`, hatchling; `train` (torch, datasets) ve `dev` (pytest, ruff) grupları.
- Kod `src/seslem/` altında alt paketlere ayrıldı: tokenizer, data, model, train, eval.
- `tests/`, `notebooks/`, `docs/gelistirme.md` eklendi.
- Sürüm tutarlılığı testi: `pyproject.toml` ile `__version__` aynı olmalı.

### Tasarım belgeleri
- `docs/veri.md`: Ön eğitim ve SFT veri setleri sayfalarından doğrulandı (bağlantı, lisans, boyut).
  - Ana kaynak FineWeb2-HQ `tur_Latn` (FineWeb-2'nin en iyi %10'u); FineWeb-2 Türkçe ~41,9 milyar kelime.
  - SFT: aya_dataset (Türkçe), everyday-conversations-tur, Marul-SFT-TR, turkish-chat-max-25k vb.
  - `lavoir-dialogues-tr` elendi (sınıflandırma verisi). `tohum-tr-talimat` ve `Turkce-Atlas-Instruct`
    lisans/kişisel veri uyarıları nedeniyle isteğe bağlı.
- `docs/tokenizer.md`: Boşluk için `▁` öneki varsayılan seçildi (ayrı token ~%30 daha uzun dizi).
  Türkçeye özel küçük/büyük harf dönüşümü ve doğrulamalı kodlama. Heceleme kuralı 18 örnekte TDK ile uyumlu.
  - Bulgu: Sabit tokenler (özel, bayt, rakam, harf, noktalama) ~410 yer tutuyor. 1.024'lük sözlükte
    hecelere ~610 yer kalıyor; pilotta 2.048 ve 4.096 karşılaştırılacak.
- `docs/mimari.md`: Ayrıntılı tasarım. Encoder ve decoder ConvNeXt benzeri (derinlemesine causal
  konvolüsyon + SwiGLU). Global transformer çıktısı bir blok kaydırılıyor. Parametreler hesaplandı:
  Seslem-300M = 293,95M, Seslem-20M = 21,51M; hece başına işlem ~53M / ~5,7M.

### İndirme planı
- Veri setleri tam indirilmeyecek; Türkçe alt kümeler akışla okunup hedefe ulaşınca durulacak.
- 20B hece için ~40 GB ham metin, ~18–20 GB indirme; çıktı `uint16` ~40 GB. Pilot ~1 GB.
- Ham metin saklanmayacak; doğrudan tokenize edilip parçalara yazılacak.

### Veri planı yenilendi: az ama çeşitli
- Karar: Dev web derlemleri yerine çok sayıda küçük, farklı alandan kaynak. Önceki 20 milyar hecelik plan bırakıldı.
- Ön eğitim: 17 kaynak, ~2,6 GB metin, ~1,2 milyar benzersiz hece; kaliteli kaynaklar 4, ham dil 2 tur → ~3,5 milyar hece.
  - Yeni: turkish-nlp-suite (OzenliDerlem alt kümeleri, Havadis, ForumSohbetleri), Wikisource, Ethosoft tarifleri.
- SFT: 12 kaynak, ~40 bin konuşma. Yeni: oasst2 (Türkçe), müşteri hizmetleri diyalogları, Vikipedi soru-cevap, genel kültür.
- Elenenler: lisansı olmayanlar (Bluesky, KI_turkish_conversation, turkish-short-stories, turkish-qa-multi-dialog),
  CC BY-NC (turkish-cuisine-qa), GPL-3.0 (turkce-atasozleri).
- Tokenize çıktı ~2,4 GB; Drive'ın ücretsiz alanına sığıyor.
- Açık soru: Veri küçüldüğü için model boyutu (300M → ~100M) pilotta yeniden değerlendirilecek.

### Karar: Seslem-300M, 15 × T4
- Donanım 15 × T4 olarak belirlendi. 300M tek T4'e sığdığı için basit veri paralelliği (DDP) yeterli.
- Sıfırdan 300M, 2B ince ayara tercih edildi: hece tokenizer ve hiyerarşik mimari ancak sıfırdan eğitimle mümkün.
- Veri aynı 17 kaynaktan büyütüldü: ~19 GB metin, ~8,9 milyar benzersiz hece, 1–3 turla ~18 milyar hece.
- SFT ~50 bin konuşmaya çıkarıldı.
- Yeni belge: `docs/egitim.md` (donanım, T4 ayarları, hiperparametreler, süre, aşamalar).
- Tokenize çıktı ~18 GB; Drive'ın ücretsiz alanını aşıyor, saklama yeri açık soru.

### Karar: iki dilli model, parametre başına 20 token
- Model iki dilli oldu: %70 Türkçe, %30 İngilizce (B seçeneği).
- Bütçe parametre başına 20 token: 296M × 20 ≈ 6 milyar hece (TR ~4,2B, EN ~1,8B). Ön eğitim 15 T4'te ~2–3 saat.
  - Not: Hece tokenleri BPE'den daha az bilgi taşıdığı için bu, BPE cinsinden parametre başına ~11'e denk geliyor.
- Veri: TR 15 kaynak ~7,4 GB; EN 5 kaynak ~6 GB (FineWeb-Edu, Cosmopedia, Vikipedi, Project Gutenberg, FineMath).
  Tokenize çıktı ~10,5 GB, Drive'ın ücretsiz alanına sığıyor.
- SFT: ~35 bin TR + ~15 bin EN (smol-smoltalk, Dolly, oasst2, aya).
- Tokenizer: sözlük 8.192; kelime düzeyinde dil seçimi; İngilizce için pyphen `en_US` (0.19 ile örnekler denendi).
  - Sorun ve çözüm: `i` harfinin büyüğü dile göre değiştiği için tek büyük harf işareti İngilizcede bozuluyordu
    (`It` → `İt`). Dile özel işaretler eklendi: `⟨B:en⟩`, `⟨BB:en⟩` (ID 12, 13).
- Mimari: sözlük büyüdüğü için Seslem-300M = 296,04M, Seslem-20M = 22,56M.

### Kod aşamaları
- `PLAN.md`'ye 10 kod aşaması eklendi (tokenizer → sözlük → veri hattı → model → eğitim → değerlendirme → pilot → ön eğitim → SFT → yayın), her biri sürüm ve bitirme ölçütüyle.

### scripts klasörü
- Proje `scripts/` klasöründeki betiklerle çalıştırılacak; betikler paketi çağıran ince sarmalayıcılar.
- Kural: uzun süren her işlem tqdm ile yüzde, miktar, hız ve kalan süre gösterecek (`docs/gelistirme.md`).

### Karar: proje adı Mozaik, girdi UTF-8 baytları
- Ad Seslem → **Mozaik** (repo `nulyx/mozaik`, paket `mozaik`). Yukarıdaki kayıtlar önceki adı kullanır.
- Hece tokenizer yerine **bayt girdisi**: sözlük 272 (256 bayt + özel tokenler). Gerekçe: iki dilli modelde
  İngilizce heceleme zayıf ve karmaşıktı; bayt iki dile eşit davranıyor, tokenizer tamamen ortadan kalkıyor,
  bayt + hiyerarşik sıkıştırma MegaByte ve BLT ile gösterildi.
- Sıkıştırma **16× (4 × 4, iki aşamalı)**: bayt → birim (~hece) → blok (~2,3 kelime). Global transformer aynı kaldı.
- Mozaik-300M = 294,90M, bayt başına ~27M işlem; Mozaik-20M = 22,73M.
- Bütçe ~13,5 milyar bayt (parametre başına ~46 bayt ≈ 20 hece ≈ 11 BPE). %70 TR / %30 EN, artık bayt olarak.
  TR ~7,85 GB benzersiz (+tekrarlar), EN ~4 GB. Diskte `uint8` + dizin, ~11,9 GB.
- Ön eğitim 15 T4'te ~3–4 saat, ~13,7 bin adım, global batch ~1M bayt.
- Hece tasarımı `docs/hece-tokenizer.md`'de pilot karşılaştırma modeli olarak korundu.
- Kod aşamaları bayt planına göre yeniden düzenlendi (sözlük aşaması kalktı, karşılaştırma modelleri eklendi).

### Logo
- `docs/assets/logo.svg` (karo ızgarasında "M" + yazı) ve `docs/assets/ikon.svg` (yalnızca karolar). README başlığına eklendi; açık ve koyu temada denendi.

### Karar: %50 TR / %50 EN, parametre başına ~90 bayt
- Dil oranı %50 Türkçe / %50 İngilizce (bayt olarak).
- Bütçe parametre başına ~90 bayt → ~26,7 milyar bayt (≈ 20 BPE tokeni, Chinchilla). TR ~11,1 GB benzersiz
  (+2,3 GB tekrar), EN ~13,3 GB. Diskte ~24,4 GB; Drive'ın ücretsiz alanını aşıyor.
- Bağlam 16.384 bayt → 1.024 blok, tüm eğitim boyunca (kademeli bağlam yok).
- Ön eğitim ~6–8 saat (15 T4), ~27 bin adım. SFT ~25 bin TR + ~25 bin EN.
- Yeni paket `src/mozaik/inference/`; önbellekli üretim `model/`'den buraya taşındı.
- Yeni belgeler: `docs/degerlendirme.md` (BPB, testler, sohbet seti, rapor), `docs/cikarim.md`
  (KV ve konvolüsyon önbelleği, ön doldurma, akışlı UTF-8, niceleme, CUDA graphs, örnekleme).
- `docs/egitim.md`: base ve SFT nasıl yapılır; eğitim sırasında sabit istemlerle ara örnek çıktılar.

### Karar: pilot yalnızca bayt + 16×
- Pilotta hece ve BPE karşılaştırması ile 8×/32× denemeleri yapılmayacak; yalnızca Mozaik-20M (bayt + 16×)
  uçtan uca denenecek: kod, veri hattı, nedensellik, BPB, örnek çıktılar, bellek ve hız.
- `docs/hece-tokenizer.md` silindi (git geçmişinde duruyor). Karşılaştırma modelleri kod aşaması kaldırıldı.

### Pilot belgesi
- `docs/pilot.md`: Mozaik-20M (22,73M) amaçları, veri, ayarlar, ara örnek çıktılar (her 250 adımda), beklenen
  gelişim, kontrol listesi, öğrenme oranı denemesi (7,5e-4 / 1,5e-3 / 3e-3) ve pilottan sonraki kararlar.
- Pilot verisi ~250 MB → **~2 GB** (parametre başına ~90 bayt, ana modelle aynı oran). 1 T4'te ~45–60 dakika.

### Betik belgesi
- `docs/betikler.md`: genel akış, ortak seçenekler, her betiğin (veri_hazirla, egit, uret, sohbet, degerlendir) seçenekleri, örnek komutları ve çıktı klasörleri; yeni betik ekleme kuralları.

### Dil kuralı ve notebook'lar
- AGENTS.md kural 8: belgeler ve raporlar Türkçe; kod, dosya/modül/betik adları, seçenekler, değişkenler,
  docstring'ler ve yorumlar İngilizce. Mevcut kod ve belgelerdeki kod örnekleri buna göre çevrildi
  (ör. `scripts/train.py`, `--data`, `<|user|>`, `Generator`, `tests/test_package.py`).
- `docs/notebooklar.md`: Pilot eğitimi **Google Colab'da tek T4 ya da L4 ile notebook'larda** yapılacak
  (01 veri, 02 eğitim, 03 öğrenme oranı denemesi, 04 değerlendirme). T4'te fp16 + GradScaler, L4'te bf16.
  Checkpoint'ler Drive'a, oturum koparsa kaldığı yerden devam. Çıkarım notebook'ları: üretim, sohbet, hız ölçümü.

## 2026-12-27 — Kod yazımı

### Aşama 1: Bayt girdisi (v0.2.0)
- `mozaik.tokenizer`: `constants`, `byte_codec` (encode/decode/render), `layout` (blok hizalaması, belge düzeni,
  kayıp maskesi), `chat_template` (blok hizalı mesajlar, yalnızca asistan maskesi, varsayılan sistem mesajı).
- Belge düzeni: `<bos> baytlar <eos> <pad>...`; `<pad>` ve `<bos>` hedefleri öğrenilmez.
- 26 yeni test: rastgele Unicode dahil kayıpsızlık, hizalama, maske.

### Aşama 2: Veri hattı (v0.3.0)
- `mozaik.data`: kaynak kaydı (20 kaynak, pilot hedefi aynı karışımdan 2 GB), temizlik, tam + MinHash tekrar
  ayıklama, `.bin`/`.idx` bayt dosyaları, ağırlıklı karışım ve blok hizalı paketleme, SFT uyarlayıcıları
  (15 kaynak), kimlik seti üretici, hazırlama akışı ve `report.json`.
- Ağ erişimi olan kısımlar sahte akışlarla test edildi; gerçek indirme ilk kez Colab'da yapılacak.
- Ruff'ta E501 kapatıldı (satır uzunluğunu biçimlendirici yönetiyor, uzun metin dizgelerine izin var).
- `tqdm` temel bağımlılık oldu. 30 yeni test.

### Aşama 3: Model (v0.4.0)
- `mozaik.model`: `config` (300m, 20m, tiny), `layers` (RMSNorm, SwiGLU, durumlu nedensel derinlemesine
  konvolüsyon, RoPE, KV önbellekli GQA + QK-norm), `encoder`, `global_model`, `decoder`, `model` (`lm_loss`).
- Nedensellik testi 12 farklı kesme noktasında (birim ve blok sınırları dahil) geçti.
- Parametreler belgeyle uyumlu: 294,905M ve 22,737M. Gradient checkpointing aynı kaybı ve gradyanı veriyor.

### Aşama 4 ve 5: Eğitim döngüsü ve çıkarım (v0.6.0)
- İki aşama birlikte gönderildi: eğitimdeki ara örnek çıktılar üreticiyi kullanıyor.
- `mozaik.train`: `TrainConfig`/`Trainer` (DDP, otomatik fp16/bf16, GradScaler, gradyan biriktirme,
  WSD/kosinüs, tqdm, doğrulama BPB'si, sabit istemlerle örnek çıktılar, atomik checkpoint, devam, dışa aktarma).
- `mozaik.inference`: paralel ön doldurma + bayt bayt üretim (KV ve konvolüsyon durumu), örnekleme
  (sıcaklık, top-k/p, tekrar cezası, UTF-8 kısıtı), akışlı UTF-8 çözücü, `ChatSession`, niceleme yardımcıları.
- `mozaik.eval.bpb`: bayt başına bit; eğitim sırasında doğrulama için kullanılıyor.
- Önbellekli üretim, 11 ön doldurma uzunluğunda tam forward ile aynı logit'leri veriyor.
- CPU'da küçük modelle uçtan uca eğitim testi: kayıp düşüyor, devam ve SFT çalışıyor.
- Henüz yok: üretimde `torch.compile`/CUDA graphs ve toplu üretim (belgede "planlandı").

### Aşama 6: Değerlendirme (v0.7.0)
- `mozaik.eval`: BPB (kaynak/dil/toplam), 5 çoktan seçmeli test (bayta göre normalize log-olasılık),
  50 soruluk iki dilli sohbet seti, hız/bellek ölçümü, Türkçe Markdown rapor.
- BILGEM test setlerinin sütun adları varsayım; ilk kullanımda doğrulanacak.

### Betikler
- `scripts/`: `prepare_data.py`, `train.py`, `generate.py`, `chat.py`, `evaluate.py`; ortak yardımcılar `mozaik.cli`.
- Uçtan uca test: tüm betikler küçük modelle CPU'da sırayla çalışıyor.
- `docs/betikler.md` gerçek seçeneklere göre düzeltildi (uygulanmayan `--workers`, `--log`, üretimde `--compile` kaldırıldı).

### Notebook'lar (v0.7.1)
- 7 Colab notebook'u: `01_pilot_data`, `02_pilot_train`, `03_pilot_lr_sweep`, `04_pilot_eval`,
  `inference_generate`, `inference_chat`, `inference_benchmark`. Açıklamalar Türkçe, kod İngilizce.
- Kurulum hücresi repoyu klonlar (özel repo için Colab Secrets'taki `GITHUB_TOKEN`) ve paketi kurar;
  GPU'ya göre hassasiyet (T4: fp16, L4: bf16) ve mikro batch seçilir; checkpoint'ler Drive'a yazılır.
- Kod hücreleri `mozaik-tiny` ile yerelde çalıştırılarak paket API'siyle uyumu denetlendi;
  `tests/test_notebooks.py` biçimi, temiz çıktıları ve derlenebilirliği denetler.
- Bütün kod aşamaları (1–6) ve pilot araçları tamam: 132 test.

### Yeniden düzenleme (v0.7.2)
- Belgeler kategorilere ayrıldı: `docs/tasarim/`, `docs/egitim/`, `docs/kullanim/`, `docs/gelistirme/`.
  Tüm bağlantılar güncellendi; `tests/test_docs.py` kırık bağlantıları yakalar.
- Betikler klasörlere ayrıldı: `scripts/data/`, `train/`, `pilot/`, `eval/`, `inference/`.
- **Karar:** Notebook'lardan vazgeçildi, silindi. İşlevleri betiklere taşındı: `pilot/train_pilot.py`
  (otomatik batch ve adım, grafik), `pilot/lr_sweep.py`, `pilot/evaluate_pilot.py`,
  `inference/benchmark.py`. Yardımcılar `mozaik.train.pilot` modülünde. `docs/notebooklar.md` kaldırıldı.

### CI
- GitHub Actions: lint + Python 3.11/3.12'de CPU PyTorch ile `pytest`; README'ye rozet eklendi.

### Yapılandırma dosyaları (v0.7.3)
- **Karar:** Pilot ve ana model aynı eğitim altyapısını kullanır; hangi modelin nasıl eğitileceği
  `configs/*.toml` dosyalarıyla yönetilir (`[model]` mimari, `[train]` eğitim, `extends` ile türetme).
- Dosyalar: `pilot.toml`, `pilot-sft.toml`, `mozaik-300m-base.toml`, `mozaik-300m-sft.toml`, `tiny.toml`.
- `train.py` artık `--config` ile çalışır; `--stage`/`--model` kaldırıldı. `pilot/train_pilot.py`
  silindi (yerine `train.py --config configs/pilot.toml`). `lr_sweep.py` de dosyadan başlar.
- `micro_batch`, `grad_accum`, `steps` için `"auto"`; çözüm `mozaik.train.autoconf`'ta.
  `mozaik.train.pilot` → `autoconf` + `curves` olarak bölündü.
- 300M ve SFT'ye özel sabit değerler koddan (`default_config`) çıkarılıp dosyalara taşındı.

### Pilot notebook'u (v0.7.4)
- `notebooks/` geri geldi, şimdilik tek notebook: `pilot_train.ipynb`. Repoyu klonlar/günceller,
  veri yoksa hazırlar (Drive), yerel diske kopyalar ve `train.py --config configs/pilot.toml` ile eğitir;
  sonunda grafik ve örnek metinleri gösterir. Eğitim mantığı ve ayarlar notebook'ta değil, betik ve
  yapılandırma dosyasında (tek altyapı).

### Pilotta SFT yok (v0.7.5)
- **Karar:** Pilot yalnızca ön eğitimdir; Mozaik-20M'e sohbet eğitimi yapılmayacak.
  `configs/pilot-sft.toml` kaldırıldı. SFT yalnızca Mozaik-300M için (`mozaik-300m-sft.toml`).

### Betikler modele göre (v0.8.0)
- **Karar:** `scripts/` modele göre klasörlendi: `data/` (veri indirme ve işleme), `pilot/` (train,
  evaluate, generate), `base/` (train, evaluate, generate), `sft/` (train — base modelden, evaluate,
  chat). Eski `train/`, `eval/`, `inference/` klasörleri ve ayrı `lr_sweep.py` / `evaluate_pilot.py` /
  `benchmark.py` kaldırıldı; öğrenme oranı denemesi `pilot/train.py --lr-sweep`, hız ölçümü her
  `evaluate.py` raporunda.
- Ortak kod `mozaik.cli` paketinde (`train`, `evaluate`, `generate`, `chat`, `data`); betikler birkaç
  satırlık sarmalayıcı. Her grup kendi yapılandırma dosyasını kullanır, aşamayı denetler.
- Kayıt yerleri argüman: veri `--data-dir`, checkpoint'ler `--checkpoint-dir` (Colab'da Drive için).
- **Canlı BPB:** eğitim çubuğunda `bpb` ve `val_bpb`; doğrulama satırı `TR · EN · toplam`;
  `log.jsonl`'da `bpb` ve dil özeti; `curves.png` eğitim BPB + TR/EN/toplam doğrulama BPB.
  Son adımda doğrulama ve örnekler iki kez çalışmıyor.
- tqdm eksikleri kapatıldı: BPB ölçümü, testler, örnek üretimi, hız ölçümü, istem dosyası.
- Pilot ve full karışımının %50 TR / %50 EN olduğu testle sabitlendi (%50,3 / %49,7).
- `tests/test_docs.py` artık belgelerde geçen her betik ve yapılandırma dosyasının varlığını da denetliyor.
- Yeni minor sürüm (0.8.0): betik arayüzü değişti.

### Veri indirme ve işleme ayrı (v0.8.1)
- **Karar:** Veri hazırlama iki ayrı betik: `scripts/data/download.py` (Hugging Face'ten akışla ham
  `.jsonl.gz` dosyalarına, `--raw-dir`) ve `scripts/data/process.py` (ham → temizlik, tekrar ayıklama,
  train/val, eğitim dosyaları, `--data-dir`; internet gerekmez). `prepare_data.py` kaldırıldı.
- İndirme hedefin 1,4 katını alır (`--overfetch`); işleme sonunda hedefin altında kalan kaynak için
  yeniden indirme ve işleme komutları yazılır (`--force`). Yarım ham dosyalar `.part` olarak kalır.
- SFT işlemesine tam tekrar, 16.384 baytı aşan ve geçersiz konuşma ayıklaması eklendi.
- Kod: `mozaik.data.raw` (indirme), `mozaik.data.prepare` (işleme), `mozaik.cli.data`.
- README "Kullanım": pilot, base ve SFT için ayrı ayrı indir → işle → eğit adımları ve Drive örneği.

### Repo herkese açık
- Notebook repoyu doğrudan klonlar; `GITHUB_TOKEN` ve Secrets adımı kaldırıldı.

### Colab'da ilerleme çubukları (v0.8.2)
- Sorun: Colab'da `!python` çıktısı terminal olmadığı için her tqdm güncellemesi yeni satır oluyordu
  (indirmede saniyede onlarca satır).
- `mozaik.progress.tqdm`: terminal ve notebook çekirdeğinde normal; düz akışta en fazla 30 saniyede
  bir satır. Eğitimde `set_postfix(refresh=False)` (her adımda zorla yeniden çizim yoktu artık).
  200 adımlık denemede borudan geçen çıktı 210 güncellemeden 8'e indi.
- Notebook betikleri `%run` ile çalıştırıyor: çubuklar Colab'da tek satırda güncelleniyor.

### Durdurma, base/SFT notebook'ları, tek komutluk betikler (v0.8.3)
- **q ile durdurma** (üç eğitimde de): terminalde `q` (Enter'sız, arka plan iş parçacığı, termios
  cbreak) o adımı bitirip checkpoint kaydeder ve çıkar. Colab'da klavye betiğe ulaşmadığı için ■ /
  Ctrl+C (`KeyboardInterrupt`) yakalanıp son tamamlanan adım kaydedilir. Çok GPU'da istek her adımda
  `all_reduce` ile paylaşılır. Durdurulan eğitimde final model yazılmaz. Gerçek terminalde (pty)
  denendi: `q` → 407. adımda checkpoint, çıkış kodu 0.
- `--checkpoint-dir` ile değerlendirme/üretim, final model yoksa `last.pt`'yi kullanır.
- `notebooks/base_train.ipynb` ve `notebooks/sft_train.ipynb` (pilot notebook'uyla aynı yapı). Tek
  GPU'da plandaki global batch korunur: base'de biriktirme 30, SFT'de 15.
- `scripts/bash/pilot.sh`, `base.sh`, `sft.sh` (+ `common.sh`): indirme → işleme → eğitim →
  değerlendirme tek komutla; `ROOT`, `CONFIG`, `SKIP_DATA`, `SKIP_EVAL`, `EVAL_ARGS`, `NPROC`,
  `TORCHRUN_ARGS`, `BASE_MODEL`. CI'da `shellcheck`; testte üçü de küçük modelle baştan sona çalışıyor.

### q: Colab giriş kutusu (v0.8.4)
- Colab'da `!python` / `!bash` hücresinin giriş kutusuna `q` + Enter yazmak eğitimi durduruyor
  (kullanıcı denedi). Giriş terminal değil de boru (pipe) olduğunda da dinleniyor; satır olarak `q`.
  Borudan `q` gönderilen denemede 237. adımda checkpoint kaydedilip çıkıldı.

### İlk Colab pilotu ve veri düzeltmeleri (v0.8.5)
- **İlk pilot (L4):** 2.594 adım, 38 dk, lr 5e-3 (kullanıcı seçti), kararlı. Doğrulama BPB (TR):
  1.000. adım 2,000 → 2.000. adım 1,922 → son 1,731. Türkçe örnekler dilbilgisi olarak büyük ölçüde
  düzgün, anlam zayıf.
- **Sorun:** Yalnızca 20 kaynağın ilk 4'ü indi (0,68 GB, %100 TR). İndirme 5. kaynakta durdu:
  ForumSohbetleri 11 config'e bölünmüş, config verilmeden yüklenemiyor. `%run` hatada hücreyi
  durdurmadığı için işleme ve eğitim 4 kaynakla sürdü. İngilizce istemler Türkçe devam etti.
- **Düzeltmeler:** ForumSohbetleri 11 forum config'i (round-robin); OzenliDerlem `data_dir` yerine
  config adı, `PopularBilim` → `PopulerBilim`. Diğer 14 kaynak Hub'dan kontrol edildi. İndirme bir
  kaynakta hata olunca devam eder, hatayı `download.json`'a yazar ve sonunda çıkış kodu 1 döner.
  İşleme eksik kaynak varsa çalışmaz (`--allow-missing` ile zorlanabilir). Notebook'lar eksik
  kaynakta hata verip durur; yerel veri kopyası Drive'daki veri değişince yenilenir.
- `docs/tasarim/veri.md`: kaynak kaynak pilot verisi tablosu (eğitim ve ham indirme miktarları).

### Notebook: paket çekirdekte görünmüyordu (v0.8.6)
- Colab'da veri hücresi `ModuleNotFoundError: No module named 'mozaik.data'` verdi. Çekirdek
  `pip install -e`'den önce başladığı için paket yolu görünmüyor, `mozaik` adı repo klasörüne
  (namespace) çözülüyordu. Betikler (`%run`) yolu kendileri eklediği için ilk denemede çıkmamıştı.
- Kurulum hücresi artık `src/`'yi `sys.path`'e ekliyor ve oturumda önceden yüklenmiş `mozaik`
  modüllerini atıyor (git pull sonrası eski kod da kullanılmıyor).

### Grafik: karışık log (v0.8.7)
- Colab'da ikinci pilot bitince `plot_curves` `KeyError: 'en'` verdi: aynı checkpoint klasöründe
  önceki (yalnızca TR) eğitimin doğrulama satırları da vardı. Grafik artık satırlar arasında farklı
  dilleri kaldırıyor; çizim hatası eğitimi başarısız saymıyor (uyarı yazılıyor).

### Yanlış checkpoint'ten devam koruması (v0.8.8)
- İkinci Colab pilotu, checkpoint klasörü temizlenmediği için ilk (yalnızca TR, 4 kaynak) modelden
  devam etmişti; sonuçları temiz değil, pilot yeni klasörle tekrarlanacak.
- Checkpoint'ler verinin özetini (`report.json`) taşıyor; farklı veriyle devam reddediliyor
  (`ResumeError`, betikte açık mesaj). `--no-resume` eski eğitimi `previous-<tarih>/`'e taşıyor.
  Devamda `log.jsonl`/`samples.jsonl` checkpoint adımına kesiliyor (tekrar eden satırlar yok).
- Colab'da hata satırında yeni kod görünüp eski kod çalışıyorsa çekirdek eski modülü tutuyordur:
  kurulum hücresi (v0.8.6+) ya da oturumu yeniden başlatmak çözer.

### Öğrenme oranı denemesi kaldırıldı, sunucu notları (v0.8.9)
- **Karar:** `scripts/pilot/train.py`'deki `--lr-sweep` / `--sweep-steps` kaldırıldı; öğrenme oranı
  `--lr` ya da yapılandırma dosyasıyla verilir.
- README: sunucuda çalıştırma (tmux, telefondan izleme, rsync ile indirme, rclone ile Drive'a gönderme).

### Devamda veri akışı (v0.8.10)
- **Hata:** Eğitim checkpoint'ten devam ederken veri akışı aynı tohumla baştan başlıyordu; model ilk
  verileri tekrar görüyor, verinin sonu hiç görülmüyordu (Colab'da oturumlara bölünen base eğitimi için
  ciddi). SFT'de de devam 1. turun başından başlıyordu.
- **Düzeltme:** Checkpoint `data_position` taşıyor (tamamlanan adımlarda okunan dizi / SFT'de mikro
  batch sayısı; yarım kalan adımın verisi sayılmıyor). `PretrainStream.skip(n)` akışı yalnızca belge
  uzunluklarıyla ileri sarıyor; SFT ilgili mikro batch'leri atlıyor. Testler: atlama ile kesintisiz
  akış birebir aynı. Eski checkpoint'lerde konum adım × biriktirme × mikro batch'ten hesaplanıyor.

### Veri bilgisi olmayan checkpoint engeli (v0.8.11)
- **Karar:** Uyarı iki kez gözden kaçtığı için, verisini kaydetmeyen (v0.8.8 öncesi) checkpoint'ten
  devam artık engelleniyor; bilerek devam için `--trust-checkpoint`.

### Base öğrenme oranı 4e-4 (v0.8.12)
- **Karar:** Pilotta 5e-3 tam veride sıfırdan başlayınca çöktü (BPB ~4,3'te takıldı); 1,5e-3 sorunsuz.
  Bu yüzden 300M base için 6e-4 yerine daha güvenli 4e-4 (T4'te fp16, küçük batch).

### Donanım: pilot 1 × L4, base ve SFT henüz belli değil (v0.8.13)
- **Karar:** 15 × T4 planı kaldırıldı. Pilot tek L4 ile eğitiliyor (~2 saat, ~1,06 adım/s);
  base ve SFT'nin donanımı henüz belli değil. Belgelerde yalnızca pilotun donanımı yazıyor.
  Kod ve ayarlar değişmedi: base adım başına ~60 dizi (~1M bayt) hedefler, biriktirme GPU
  sayısına göre ayarlanır.

### Örneklerde bitiş nedeni (v0.8.14)
- **Karar:** Eğitim örnekleri, `generate.py` ve `chat.py` her çıktının sonuna neden bittiğini yazar:
  `(eos)` / `(end)` model kendisi bitirdi, `(sınır)` bayt sınırına ulaşıldı. Böylece pilot, base ve
  SFT'de modelin durmayı öğrenip öğrenmediği görülür. `samples.jsonl`'da `stop` alanı.

### Paralel veri işleme, torch zorunlu (v0.8.15)
- **Karar:** `process.py --workers`: varsayılan bütün çekirdekler, `--workers N` ile sınır; çekirdek
  sayısından büyükse uyarı verip çekirdek sayısını kullanır. Temizlik ve tekrar anahtarları işçilerde,
  tekrar kararları ve yazma ana süreçte sırayla; çıktı işçi sayısından bağımsız, birebir aynı.
  Tek çekirdekte tam veri işleme saatler sürüyordu.
- **Karar:** torch zorunlu bağımlılık (model, eğitim ve çıkarım onsuz çalışmıyor). `datasets` yeni
  `[data]` paketinde; `[train]` kaldırıldı.

### Base verisinin adı: full → base (v0.8.16)
- **Karar:** Veri hedefleri model adlarıyla aynı: `pilot` / `base` / `sft` (`--target base`,
  `data/base`, `data/raw/base`). `--target full` uyarıyla `base` olarak kabul edilir.
- Pilot modeli (Mozaik-20M, 7.630 adım) GitHub Releases'ta `mozaik-20m-v1` olarak yayınlanacak.

### Pilot modeli yayında (28 Aralık 2026)
- Mozaik-20M base (`mozaik-20m-base.pt`, 91 MB) yayınlandı: [mozaik-20m-v1](https://github.com/nulyx/mozaik/releases/tag/mozaik-20m-v1).
  Veri atıfları şimdilik release notunda; `ATTRIBUTION.md` 10. aşamada.

### Veri hattında bellek; MinHash kaldırıldı (v0.8.17)
- **Sorun:** Tam veri indirmesi Colab'ın 12 GB RAM'inde ikinci kaynakta (`wiki_tr`) çöktü. Akışla
  okuyan kütüphaneler belleği geri vermediği için bellek kaynaktan kaynağa birikiyordu; 10.000
  satırlık karıştırma tamponu da kitap ve PDF kaynaklarında GB'larca yer tutuyordu.
- **Karar:** Her kaynak ayrı alt süreçte iner; karıştırma tamponu ~64 MB metinle, işlemede sırada
  bekleyen metin ~256 MB ile sınırlı. Ölçüm: kaynak bitince bellek ~0,3 GB'a iniyor (önce 2,8 GB'ta
  kalıyordu); uzun belgelerde tepe hâlâ ~2,7 GB (`datasets`'in okuma biçimi).
- **Karar:** Yakın tekrar ayıklaması (MinHash) kaldırıldı: pilotta tekrar ayıklama verinin ~%0,5'ini
  atıyordu, büyük kaynaklar zaten ayıklanmış; MinHash ise sürenin ve belleğin çoğunu harcıyordu.
  `--no-near-dedup` kaldırıldı. Gerekçe ve pilot oranları: `docs/tasarim/veri.md`.

### ForumSohbetleri: JSON satırları doğrudan okunuyor (v0.8.18)
- **Sorun:** Tam veri indirmesinde `forum_tr` `CAPACITY: This parser can't support a document that
  big` hatası verdi. Sebep disk değil: pyarrow'un JSON okuyucusu 1 MiB'ten uzun satırları okuyamıyor
  (`donanimhaber`'de 3 konu, en uzunu 1,5 MB) ve `datasets`'te bunu aşan bir ayar yok.
- **Karar:** ForumSohbetleri'nin `.jsonl` dosyaları Hub'dan satır satır Python'un JSON okuyucusuyla
  okunuyor (`raw_jsonl`). Denendi: `donanimhaber`'in tamamı (162.525 konu, 426 MB) ve 11 forumdan
  karışık 300 MB hatasız okundu.

### README görselleri, emojiler kaldırıldı (v0.8.19)
- README, PLAN ve `docs/README.md`'deki emojiler kaldırıldı. Yol haritasında ve PLAN'da durumlar
  yazıyla (Tamam, Kısmen, Sıradaki, Bekliyor); dil rozetinde bayraklar yok.
- Logoyla aynı karo stilinde yeni görseller (`docs/assets/`): `mimari.svg` (bayt → birim → blok →
  global transformer → birim → bayt; emojili Mermaid şemasının yerine), `bayt-girdisi.svg` ("Çiçek"
  bir 16 baytlık blokta) ve bölüm başlıkları için 3 × 3 karo ikonlar (`ikonlar/`). Açık ve koyu
  temada denendi.

### Proje tanımı (v0.8.20)
- **Karar:** "CV ve hobi" ifadeleri kaldırıldı; Mozaik deneysel bir model mimarisi çalışması olarak
  tanımlanıyor (`PLAN.md`, kimlik setindeki 3. cevap TR/EN).

### İngilizce README (v0.8.21)
- **Karar:** GitHub'da ana dil Türkçe kalıyor; yabancı ziyaretçiler için kısa bir `README.en.md`
  eklendi (ne olduğu, mimari, kurulum, kullanım, yol haritası). İki README başında dil bağlantısı var.
- AGENTS.md kural 8'e istisna: `README.en.md` İngilizce, `README.md` ile birlikte güncellenir.
- Hugging Face model kartı ileride İngilizce olacak (kısa Türkçe özetle).
- Test: iki README'deki sürüm rozeti `pyproject.toml` ile aynı olmalı.

### Hugging Face (v0.8.22, 29 Aralık 2026)
- **Karar:** `huggingface_hub` isteğe bağlı `[hf]` ekinde; modeli indirmek için `hf download`.
- Pilot modeli [bilgicoderteam/Mozaik-20M-Pilot-Base](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base) reposuna yüklendi: `.pt` (koddaki
  `Generator.load` ile), `model.safetensors` + `config.json` (aynı ağırlıklar, birebir doğrulandı),
  `samples.json` ve İngilizce model kartı (Mozaik'in anlamı, mimari, kullanım, sınırlar, veri atıfları).
  BPB raporu henüz yok; pilot değerlendirmesinden sonra karta eklenecek.

### Demo sayfası (v0.8.23, 29 Aralık 2026)
- **Karar:** Gradio demosu repoda: `mozaik.demo` (sayfa, akışlı tamamlama, Hub'dan indirme),
  `scripts/demo/app.py`, isteğe bağlı `[demo]` eki (`gradio`, `huggingface_hub`). Model verilmezse
  pilot modeli Hugging Face'ten iner. Belge: `docs/kullanim/demo.md`.
- Hugging Face Space açılamadı: ücretsiz CPU'da Gradio Space için kişisel hesapta PRO,
  organizasyonda Team planı gerekiyor. Space kararı 300M aşamasına bırakıldı; demo HF'ye konmadı.
- Model kartına "Quick start" eklendi: repoyu klonlamadan `pip install "mozaik[hf] @ git+…"`.

### Demoda bitiş nedeni (v0.8.24)
- Demo sayfası çıktının altında üretimin neden bittiğini yazıyor (`<eos>`, `<|end|>`, bayt sınırı).
- Pilotta EOS ölçüldü (örnekleme kapalı, 1.200 bayt): ortalama olasılık %0,002–0,016, en fazla %2;
  hiç seçilmedi. Hata değil: EOS belge başına bir kez geçiyor ve top-p 0,9 bu kadar küçük olasılığı
  kesiyor. Durmayı SFT'deki `<|end|>` öğretecek.

### Hassasiyet kararları; demoda model seçimi (v0.8.25)
- **Karar:** Eğitim karışık hassasiyetle (bf16, eski kartlarda fp16 + GradScaler; ağırlık ve
  optimizer fp32). Yayın: pilot fp32; base bf16 safetensors + fp32; SFT bf16 safetensors. SFT base'in
  fp32 dosyasından başlar. Ayrıntılar `PLAN.md` "Hassasiyet ve kayıt biçimi".
- Ölçüm: 300M ayarlı model bu dizüstü CPU'da (i5-1135G7) fp32 ~180 bayt/s, int8 ~250 bayt/s üretiyor;
  fp32 süreç belleği ~1,8 GB. Yani 300M yerelde CPU'da kullanılabilir.
- **Karar:** Tek demo, iki sekme: Generate (pilot, base) ve Chat (SFT). Model listesi `MODELS`
  tablosundan; yalnızca yerel dosyası verilen ya da Hub'da yayınlanan modeller görünür, base ve SFT
  yayınlanınca kod değişmeden eklenir. `--checkpoint`/`--repo`/`--file` yerine `--pilot`, `--base`,
  `--sft`, `--offline`. Base ve SFT repo adları planlanan adlar.

### Kod ve mimari denetimi, hata düzeltmeleri (v0.8.26, 29 Aralık 2026)
- **Kritik düzeltmeler:**
  - `KeyStop`: gerçek terminalde `stdin` dosya tanımlayıcısı `0` olduğu için `0 or _pipe_stdin()`
    yanlışlıkla dinleyiciyi atlıyor ve çıkışta `tcsetattr(None, ...)` ile çöküyordu; `None`
    denetimi düzeltildi.
  - `byte_shuffle`: `_row_bytes` artık liste/sözlük içindeki metinleri de sayıyor (`ForumSohbetleri`
    tüm veri setini RAM'e yığmıyor).
  - SFT devam etme: `Trainer`, `resume` varsa `cfg.init`'i gereksiz yere yüklemiyor; `base.pt`
    olmasa da `last.pt`'den devam ediyor.
  - `Utf8Constraint`: RFC 3629'daki `0xE0`, `0xED`, `0xF0`, `0xF4` ikinci bayt kısıtları eklendi.
  - `auto_batch("auto")`: CPU'da `torch.device("auto")` hatası giderildi.
- **Eğitim, çıkarım, veri ve betik düzeltmeleri:**
  - `cli/train.py` DDP çıkışında `dist.destroy_process_group()` çağırıyor; `setup_distributed`
    60 dakikalık zaman aşımı kullanıyor; `bytes_per_s` örnek/doğrulama/kayıt sürelerini dışarıda
    bırakıyor.
  - Gradyan biriktirme mikro-batch'leri hedef bayt sayısına göre ağırlıklandırıyor; bitmiş bir
    eğitim yeniden çağrıldığında `nan` kayıp ve çift doğrulama satırı yazmıyor; boş `SftDataset`
    sonsuz döngü yerine hata veriyor.
  - `Trainer`, `[model].max_seq_len` değerini `seq_len` ile daraltmıyor; `MozaikConfig` çift
    `head_dim` denetliyor; `init_weights` artık `CausalDWConv` ağırlığını da ölçekliyor; `wsd_lr`
    `warmup > decay_start` durumunda kesintisiz; `load_checkpoint` RNG durumunu geri yüklüyor.
  - `dynamic_int8` ağırlık boyutu ve veri tipi (`int8`) hız ölçümünde doğru raporlanıyor;
    `measure_speed` istemi bağlam penceresine sığdırıyor; `score_choices` boş ve çok uzun
    seçenekleri güvenle işliyor; `repetition_window == 0` düzeltildi.
  - `prepare_pretraining` kaldığı yerden devamda bitmiş kaynakların parmak izlerini tekrar
    ayıklayıcıya yüklüyor; `shards.py` nokta içeren adları koruyor; `oasst_conversations` sondaki
    cevapsız kullanıcı turunu atarak konuşmayı kurtarıyor; `identity.py` boşluk ve `?` varyasyonu
    düzeltildi; `download_main` diğer kaynakların eski hatalarıyla takılmıyor.
  - `ChatSession.set` ve `sft/chat.py` `/set` geçersiz ayarlarda çökmüyor; `common.sh` `launcher()`
    `CUDA_VISIBLE_DEVICES`'a uyuyor; Colab notebook'ları ve belgeler (`egitim.md`, `gelistirme.md`,
    `degerlendirme.md`, `betikler.md`, `PLAN.md`) kodla uyumlu hale getirildi.

### İkinci denetim: uç durum düzeltmeleri (v0.8.27, 29 Aralık 2026)
- `Trainer`: `cfg.init` yüklemesinde `restore_rng=False` (SFT başlangıcında `--seed` korunur);
  DDP'de `grad_accum == 1` iken de hedef bayt ağırlıklandırması aktif; `eval_bytes=0` ve boş
  `report.json` güvenli.
- Çıkarım ve sohbet: `repetition_penalty <= 0` reddediliyor; bağlamı aşan mesajda `ChatSession.ask`
  kullanıcı turunu geri alıyor, `sft/chat.py` ve Gradio demosu çökmüyor; `/set` bilimsel gösterimi
  (`1e-2`) destekliyor; `byte_codec.render` negatif ID'lerde çökmüyor.
- Veri ve değerlendirme: `prepare_pretraining` erken `break`'te işçi üretecini kapatıyor (`closing`);
  `dedup.py` Türkçe `İ` harfini bölmeden normalleştiriyor; `oasst_conversations` döngüsel ağaçlara
  karşı korumalı; `cli/evaluate.py` 16'nın katı olmayan `--seq-len`'i baştan reddediyor.

### Çıkarım, safetensors/int4, WSD soğuma, SFT paketleme ve demo dosya seçici (v0.8.28, 30 Aralık 2026)
- **Çıkarım:** `Generator`'a toplu üretim (`prefill_batch`, `next_logits_batch`, `feed_batch`,
  `generate_ids_batch`, `complete_batch`) ve `torch.compile` (`Generator.compile()`, CLI'da
  `--compile`, `generate.py --batch-size`) eklendi. Farklı uzunluktaki istemlerde tekli üretimle
  birebir eşdeğerlik doğrulandı.
- **Yayın ve niceleme:** `export_model` ve `load_model` hem `.pt` hem saf-PyTorch uyumlu
  `.safetensors` (bf16/fp32, header `model_config` ya da komşu `config.json`) destekliyor; CPU'da
  bf16 dosyalar otomatik fp32'ye çevrilir; `.pt` yüklemede önce `weights_only=True` denenir.
  Gerçek paketli 4-bit ağırlık niceleme (`Int4Linear` / `quantize_int4`, `--precision int4`) ve
  `dynamic_int8` için `torchao` desteği eklendi.
- **Eğitim:** WSD soğuma karışımı (`cooldown_boost`, %50 TR / %50 EN korunarak kaliteli kaynakları
  artırır), SFT uzunluk gruplama (bucketing) ve blok hizalı konuşma paketleme (`pack_sft`), ayrıca
  eğitim sonunda isteğe bağlı bf16 `.safetensors` dışa aktarma (`export_safetensors`) eklendi.
- **Demo (Gradio):** `scripts/demo/app.py` artık `--checkpoint-dir` ile `pilot/`, `base/`, `sft/`
  dosyalarını otomatik buluyor; dosyası olmayan modeller seçilemiyor; `--checkpoint-dir` verilmezse
  sayfadaki dosya seçici (`gr.File`) ile `.pt`/`.safetensors` dosyaları seçilip anında kullanılabiliyor.

### Konuma özel decoder projeksiyonları ve mimari resume koruması (v0.8.29, 30 Aralık 2026)
- **Karar:** `LocalDecoder`'a MegaByte tarzı konuma özel projeksiyonlar (`split_projections`)
  eklendi: `summary_proj` (`d_global → 4 × d_unit`) ve `unit_proj` (`d_unit → 4 × d_byte`) her
  birime ve her bayta kendi alt-vektörünü verir.
- **Geriye uyumluluk:** `MozaikConfig.split_projections` varsayılanı `False` olduğu için yayındaki
  `mozaik-20m-base.pt` (v1) `generate.py`, `evaluate.py` ve Gradio demo (`app.py`) ile hiç
  değişiklik gerekmeden çalışmaya devam eder.
- **Güncel yapılandırmalar:** Hem 20M (`configs/pilot.toml`, `23,41M`) hem 300M
  (`configs/mozaik-300m-base.toml`, `configs/mozaik-300m-sft.toml`, `297,61M`) ve `tiny.toml`
  `split_projections = true` ile tanımlı.
- **Mimari resume koruması:** `Trainer`, checkpoint'ten devam etmeden önce `model_config`
  farklarını denetler (`_architecture_diff`); mimari uyuşmuyorsa açık bir Türkçe `ResumeError`
  verir (checkpoint tek seferde okunur).

### Mimari optimizasyonu (v0.8.30, 30 Aralık 2026)
- **Birleştirilmiş projeksiyonlar:** `Attention` katmanındaki üç ayrı `wq`/`wk`/`wv` matrisi tek
  bir `wqkv` projeksiyonunda birleştirildi; `SwiGLU` katmanındaki `w_gate` ve `w_up` matrisleri
  tek bir `w_gate_up` projeksiyonunda birleştirildi (parametre sayısı sabit, GEMM çekirdek sayısı
  ve bellek trafiği azaltıldı).
- **Doğal SDPA GQA ve hızlı çekirdekler:** `Attention`, PyTorch'un doğal `enable_gqa=True`
  desteğini kullanarak `repeat_interleave` kaynaklı ekstra KV kopyalarını kaldırdı (eski PyTorch
  sürümlerinde otomatik geri dönüş korunur). `RMSNorm` fp32'de `F.rms_norm` çekirdeğini kullanır;
  `RotaryEmbedding` blok düzeyinde `cos`/`sin` tablolarını önceden hesaplayıp önbellekler;
  `CausalDWConv` eğitim yolunda `F.pad` ile gereksiz tensör birleştirmesinden kaçınır.
- **Standart konuma özel decoder ve çıkarım dilim önbelleği:** Eski `split_projections=False`
  dallasması kaldırılarak MegaByte tarzı konuma özel projeksiyonlar standart hale getirildi.
  `Generator`, `summary_slots` (16 baytta bir) ve `unit_slots` (4 baytta bir) projeksiyonlarını
  önceden hesaplayıp önbellekler; tekil bayt adımlarında gereksiz projeksiyon GEMM'i yapılmaz.
- **Uyumluluk koruması:** `Trainer` (resume) ve `load_model` artık yalnızca yapılandırma farkını
  değil, `state_dict` anahtar/şekil uyuşmazlıklarını da yakalayarak eski v1 pilot checkpoint'lerine
  karşı açık Türkçe hata üretir. GitHub Release `mozaik-20m-v1` ve Hugging Face
  `bilgicoderteam/Mozaik-20M-Pilot-Base` sayfalarına uyumluluk notu eklendi.

### Çekirdek mimari ve eğitim yükseltmeleri (v0.8.31, 30 Aralık 2026)
- **Belge-içi dikkat maskesi (`block_document_mask`):** `GlobalTransformer`, paketli ön eğitim
  (`<bos>`) ve paketli SFT (`<|system|>`) dizilerinde yeni belgenin önceki belge bloklarına dikkat
  vermesini engeller; tek belgeli dizilerde ve çıkarımda sıfır maliyetli `is_causal=True` yolu
  korunur. Nedensellik testleri sınır tokenleriyle doğrulandı.
- **Bağımsız `lm_head` (untied):** Çıkış projeksiyonu (`Linear(d_byte, 272)`) `embed` tablosundan
  ayrıldı (+52K / +104K parametre).
- **Hafif 1 adımlık MTP (`MTPModule`, DeepSeek-V3 tarzı):** `mtp_depth = 1`, `mtp_weight = 0.1`.
  Eğitimde `y1[:, t]` + `embed(ids[:, t])` birleşimini tek nedensel `ConvBlock` ve ortak `lm_head`
  üzerinden geçirerek `t+1` baytını tahmin eder (`<pad>`, `<eos>`, `<|end|>` sınırları maskelenir).
  Çıkarımda çalışmaz (sıfır gecikme); SFT'de `mtp_weight = 0.0` ile dondurulur (DDP uyumlu).
- **Eğitimde `z_loss`:** `training_loss`, geri yayılıma `z_loss_weight = 1e-4` logit
  düzenlileştirmesi eklerken loglanan kayıp ve doğrulama BPB'sini saf cross-entropy olarak korur.
- **Hibrit Muon + AdamW optimizatörü (`src/mozaik/train/optim.py`):** Saf PyTorch (5 adımlık
  Newton-Schulz + RMS ölçekleme); 2B gizli matrislerde Muon, gömme/`lm_head`/norm/bias/conv
  ağırlıklarında AdamW. `optimizer = "muon"` (ön eğitim varsayılanı), SFT'de `"adamw"`, CLI'da
  `--optimizer muon|adamw`.
- **`rope_theta = 100_000` + YaRN (`rope_scale`):** Ön eğitim `rope_theta = 100_000`,
  `rope_scale = 1.0` ile başlar; ileride uzun bağlam uzatması için `rope_scale > 1.0` verildiğinde
  `RotaryEmbedding` otomatik olarak YaRN (NTK-by-parts frekans rampası + `mscale`) uygular.
- **Güncel parametre sayıları:** Mozaik-300M **299,19M**, Mozaik-20M **23,84M**.

### Pilot v2 yayında (30 Aralık 2026)
- Pilot v2 (`mozaik-20m-base.pt`, kelime sınırlı bloklar, 24,12M, 6.242 adım, `configs/pilot.toml`)
  v1'in yerine yayınlandı: Hugging Face [bilgicoderteam/Mozaik-20M-Pilot-Base](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base)
  (`.pt`, `model.safetensors` + `config.json`, `samples.json`, İngilizce model kartı) ve GitHub
  Release `mozaik-20m-v2`. `mozaik-20m-v1` release'i ve etiketi kaldırıldı; v1 dosyaları HF
  reposunun geçmişinde (`2a16180`) duruyor.
- Doğrulama: güncel kodla yükleniyor, safetensors kopyası birebir aynı, demo (`--pilot`) metin
  üretiyor; CPU'da ~370–460 bayt/s. BPB raporu henüz yok (`reports/pilot.md`).
- README'lerdeki v1 uyumluluk notları ve `git checkout 37e8e7c` adımı kaldırıldı.

### Pilot v2 sonuçları (30 Aralık 2026)
- Son adımda (6.242) doğrulama BPB'si: TR **2,158** · EN **1,866** · toplam **2,077**. Son eğitim
  kaybı 1,0838 nat/bayt (≈ 1,564 bit/bayt, son 10 adımın ortalaması).
- Hugging Face model kartına, `mozaik-20m-v2` release notuna, `docs/egitim/pilot.md`'ye ("Sonuçlar:
  pilot v2") ve README'lere eklendi. Pilot kontrol listesinde testler, TR/EN BPB ve çıkarım işaretlendi.
- Not: eğitim kaybı ile doğrulama toplamı arasında ~0,51 bit/bayt fark var. Eğitim karışımında büyük
  kaynaklar ağır basıyor, doğrulamada her kaynak ~1 MB; fark kaynak bazında BPB (`evaluate.py`) ile
  incelenecek.

**Sonraki adım**: Colab'da `notebooks/pilot_train.ipynb` (ya da `scripts/pilot/train.py`), ardından
`scripts/pilot/evaluate.py` ve `scripts/pilot/generate.py`.

### PLAN durum düzeltmeleri (30 Aralık 2026)
- **Karar:** Pilot aşaması yeniden açık. v1 pilotu eski mimariyle (`v0.8.16`) eğitilip yayınlandı;
  güncel mimari (`v0.8.31`) henüz hiç eğitilmedi, `docs/egitim/pilot.md` kontrol listesi ve
  `reports/pilot.md` yok. `PLAN.md` ve README yol haritasında pilot "Sıradaki: v2", 300M ön eğitimi
  "Bekliyor".
- `PLAN.md` kod aşamaları tablosu güncellendi: veri hattı Tamam (pilot verisi hazırlandı); çıkarım,
  değerlendirme ve pilot satırları v1/v2 ayrımıyla.
- Global batch: `mozaik-300m-base.toml`'daki GPU başına 2 × 2 = 4 dizi ~1M bayta ancak 15 GPU'da
  ulaşıyor (15 × T4 planından kalma). `PLAN.md` ve `docs/egitim/egitim.md` buna göre düzeltildi;
  başka GPU sayısında `--grad-accum` elle verilir, base notebook'u kendisi hesaplar.
- Eski kalan maddeler: bf16 safetensors dışa aktarma hazır (v0.8.28); MTP ertelenenlerden çıktı
  (yalnızca hızlı çıkarım kullanımı erteleniyor); tam verinin indirilmesine v1 pilotundan sonra
  başlandığı yazıldı; gradient checkpointing hazır.

### Belge yalıtımı ve küçük düzeltmeler (v0.8.32, 30 Aralık 2026)
- **Sorun:** v0.8.31'deki belge maskesi yalnızca global transformer'ı ayırıyordu. Encoder/decoder
  konvolüsyonları ve decoder'ın blok özeti belge sınırını geçiyor, paketli dizideki yeni belgenin
  ilk 2–3 bloğu önceki belgeden etkileniyordu (minik modelde ilk blokta logit farkı ~0,45; mevcut
  test encoder girdilerini eşitlediği için görmüyordu). Çıkarımda belge temiz başladığı için
  eğitim ve çıkarım farklıydı.
- **Karar:** Paketli dizideki her belge tek başına işlenmiş gibi hesaplanır: konvolüsyonlar sınırda
  sıfır geçmişle başlar (`layers.Boundaries`; düzeltme yalnızca blok sınırlarında hesaplanır),
  decoder'ın ilk bloğu, birimi ve baytı `block_start`/`unit_start`/`byte_start` alır, MTP aynı
  sınırları kullanır. Fark artık float hatası düzeyinde (~4e-7; `tests/model/test_packing.py`).
  Sınır konumunun kendi logit'i yeni bir dizinin 0. konumuyla aynıdır; hedefi (`<bos>` /
  `<|system|>`) hiçbir kayıpta öğrenilmediği için sızıntı değildir, nedensellik testi buna göre
  güncellendi.
- **Maliyet:** İlk denemede (her katmanda iki tam boylu ek konvolüsyon) CPU'da +%23'tü; blok sınırı
  başına düzeltmeyle +%2,2 (Mozaik-20M, 4.096 bayt, 8 belge, ileri + geri).
- `MozaikConfig`: `byte_kernel − 1 ≤ 16` ve `unit_kernel − 1 ≤ 4` denetimi (konvolüsyon bir
  bloktan geriye uzanmamalı).
- **Muon:** Birleştirilmiş matrisler (QKV, SwiGLU gate/up, decoder'ın konuma özel `summary_proj` /
  `unit_proj` yuvaları) v0.8.30'dan beri Muon'da tek matris olarak ortogonalleştiriliyordu; artık
  her parça ayrı bir katman gibi (`fused_row_splits`). Test: birleştirilmiş matrisin güncellemesi,
  parçaların ayrı ayrı güncellemesiyle aynı.
- **Eğitim döngüsünde eşitlemeler:** Mikro adım başına `n.item()` / `ce_loss.item()`, adım başına
  gradyan normu ve MTP kaybındaki `m_n.item()` kaldırıldı. Toplamlar GPU'da tutuluyor; kayıp ve
  gradyan normu 10 adımda bir (`log_every`) okunuyor, çubuktaki kayıp da 10 adımda bir güncelleniyor.
  Adım başına kalan eşitlemeler: fp16'da GradScaler'ın kendi denetimi, çok GPU'da `q` bayrağı.
- **`ReduceOp.AVG`:** Hedef sayısı SUM ile toplanıp GPU sayısına bölünüyor (her backend'de çalışır).
  Not: kurulu PyTorch 2.16'da gloo AVG'yi destekliyor, eski kod da 2 süreçli CPU eğitiminde çalıştı;
  değişiklik `torch>=2.4`'ün eski sürümleri için. Yeni test: `torchrun` ile 2 CPU sürecinde base
  eğitimi (`tests/test_scripts.py`).
- `encoder.py` docstring'i düzeltildi: gömme artık çıkış katmanıyla paylaşılmıyor.
- Parametre sayıları değişmedi (299,19M / 23,84M); v0.8.31 ile eğitilmiş checkpoint yok.

### MTP kapatıldı, blok içi konum tanısı (v0.8.33, 30 Aralık 2026)
- **MTP varsayılan kapalı** (`mtp_depth = 0`; pilot ve 300M yapılandırmaları, `MozaikConfig`
  varsayılanı). Ölçüm (ileri + geri, CPU): MTP eğitim hesabının 300M'de %6,4'ü, 20M'de %12,7'si.
  Global model zaten her blokta sonraki 16 baytı öngördüğü için katkısı belirsiz; küçük modellerde
  literatür de kazanç göstermiyor. Kod duruyor; `mtp_depth = 1` + `mtp_weight = 0.1` ile açılır.
  `tiny` MTP'li kaldı, böylece testler o yolu kapsamaya devam ediyor.
- Parametre sayıları: Mozaik-300M 297,71M (önce 299,19M), Mozaik-20M 23,46M (önce 23,84M). Bayt
  başına ~27,2M / ~3,4M çarpma-toplama ve FLOP bütçeleri değişmedi (zaten MTP'siz hesaplanmıştı).
- **Blok içi konum tanısı** (`eval/blocks.py`): pilot ve base değerlendirmesi, BPB'yi bloğun
  içindeki konuma göre (0–15) ve kelime başı baytları için ayrıca raporluyor. Kelimenin bloğun
  neresinde başladığı rastgele olduğu için bu, sabit 16 baytlık sınırların maliyetini ölçen doğal bir
  deney. Rapor iki kaba kazanç tahmini veriyor (kelime başı blok başında / ilk birimde olsaydı).
  Karar pilot v2'den sonra: ~%2'den az → 16 bayt kalır; ~%2–5 → n-gram hash gömmeleri; ~%5'ten
  fazla → 300M'den önce kelime sınırlı bloklar. Kelime sınırlı tasarımda sınır kararı nedensel
  olmalı (yalnızca görülmüş baytlara dayanmalı).
- `pilot.md`: kontrol listesine blok kararı eklendi; "T4 başına" kalıntısı ve rapor yolu
  (`reports/pilot.md`) düzeltildi.

### Kelime sınırlı bloklar plana eklendi (30 Aralık 2026)
- Kelime sınırlı bloklar, `[model] block_mode = "fixed" | "word"` seçeneği olarak PLAN'a eklendi
  (varsayılan `"fixed"`). Önerilen uygulama "sabit yuva": blok 24 baytlık bir yuva, en az 16 bayt
  dolduktan sonraki ilk boşlukta kapanır ve kalanı `<pad>` olur; tensörler dikdörtgen kalır.
- Repo metinlerinde simülasyon: blok sınırlarının ~%73'ü kelime ortasında. 16 / 24 kuralıyla blok başı
  ~20 dolu bayt, blok başında başlayan kelime oranı ~%6'dan ~%27–29'a çıkıyor, 300M hesabı kabaca
  −%5. Bir blok 2–3 kelime taşıdığı için yalnızca ilk kelime hizalanıyor.
- Bu yüzden v0.8.33 tanısının kazanç tahmini iyimser; kuralın gerçekten hizalayacağı kelime başlarına
  göre düzeltilmesi PLAN'da ilk adım. Karar sırası: tahmin düzeltmesi → pilot v2 → eşik aşılırsa
  özellik → pilotta eşit hesapla karşılaştırma.

### Blok tanısının kazanç tahmini düzeltildi (v0.8.34, 30 Aralık 2026)
- **Sorun:** v0.8.33'teki tahminler bütün kelime başlarının blok başına (ya da ilk birime)
  taşınabileceğini varsayıyordu. Kelime sınırlı bloklarda bir blok 2–3 kelime taşıdığı için yalnızca
  ilk kelime hizalanır; tahmin bu yüzden kabaca dört kat iyimserdi.
- **Düzeltme:** Tanı, PLAN'daki kelime sınırlı blok kuralını (24 baytlık yuva, en az 16 bayt dolunca
  ilk boşlukta kapanır) değerlendirme metninde çalıştırıyor (`word_block_positions`). Her kelime başı
  kuraldaki konumuna taşınıp o konumun ölçülen BPB'siyle fiyatlanıyor; 16. bayttan sonraki konumlara
  15. konumun değeri veriliyor. Rapor tahmini kazancı, bütün kelime başlarının hizalandığı üst sınırı
  ve hizalanan kelime başı oranlarını (sabit / kelime sınırlı) yazıyor. "İlk birimde" tahmini kaldırıldı.
- Repo metinlerinde yapay bir maliyet profiliyle (kelime başı maliyeti konumla doğrusal artıyor):
  hizalanan kelime başı %6,2 → %29,1; tahmini kazanç üst sınırın 0,21 katı.
- **Karar kuralı yenilendi:** tahmini kazanç ~%2'den fazlaysa kelime sınırlı bloklar yazılıp pilotta
  karşılaştırılır; tahmini kazanç küçük ama üst sınır ~%3'ten fazlaysa n-gram hash gömmeleri; ikisi de
  küçükse 16 bayt kalır.

### Kelime sınırlı bloklarda yuva boyu: en çok 24 bayt (30 Aralık 2026)
- Kelime modunda blok yuvası 24 bayt (6 birim), en az doluluk 16 bayt olarak kararlaştırıldı.
- 32 ile karşılaştırma (repo metinleri): hizalanan kelime oranı 24'te %29 / %26 (TR / EN), 32'de
  %32 / %28; dolgu payı ~%17'ye karşı ~%35; 300M hesabı ~−%5'e karşı ~+%3–5. 32 bayt düzeyindeki konum
  sayısını ve belleği %33 artırıyor. Küçük hizalama kazancı bu maliyete değmiyor.

### Kelime sınırlı bloklar varsayılan olacak (30 Aralık 2026)
- Plan değişti: `block_mode` varsayılanı `"word"` olacak (24 baytlık yuva, en az 16 bayt); sabit 16
  baytlık bloklar karşılaştırma için seçenek olarak kalacak. Özellik artık koşullu değil.
- Yeni sıra: özellik yazılır → pilot v2 `"word"` ile, karşılaştırma için eşit hesapla `"fixed"` bir
  pilot da → sabit bloklar açıkça iyi çıkarsa varsayılan `"fixed"`e döner, değilse 300M `"word"` ile
  eğitilir. Blok içi konum tanısı sabit bloklu pilotta yorum için okunur.
- Sonuç: pilot v2 özellik yazılana kadar bekliyor; karşılaştırma ikinci bir pilot koşusu gerektiriyor.
- Kod henüz yalnızca sabit blokları destekliyor; mimari belgeleri bu yüzden 16 baytlık blokları anlatıyor.

### Kelime sınırlı bloklar yazıldı ve varsayılan oldu (v0.8.35, 30 Aralık 2026)
- **Kural:** Blok 24 konumluk bir yuvadır (6 birim). Blok içi `p`. konumdaki tokenden sonra blok
  kapanır: token boşluk / sekme / `\n` / `\r` ve `p + 1 ≥ 16` ise, token `<eos>` / `<|end|>` ise ya da
  yuva dolmuşsa. Kalanı `<pad>` olur. Kural nedenseldir; üretimde dolgular `Generator` tarafından
  kendiliğinden beslenir, örneklenmez ve çıktıya eklenmez. Sabit mod (`"fixed"`, 16 bayt) seçenek
  olarak kaldı; orada yalnızca `<eos>` / `<|end|>` bloğu erken kapatır.
- **Kod:** `mozaik.tokenizer.BlockLayout` iki modu da uygular (`arrange`, `document`,
  `document_length`, vektörel blok başı hesabı). Model kodu değişmedi; `MozaikConfig`'e
  `block_mode = "word"` ve `word_min_fill = 16` eklendi, varsayılan `units_per_block = 6`,
  `max_seq_len = 24576`. Veri yükleyici, SFT, sohbet şablonu (üretim istemi açık kalır), üretim
  (tekli ve toplu), sohbet geçmişi, BPB, testler ve blok tanısı modelin blok düzenini kullanır.
- **Geriye uyumluluk:** `block_mode` alanı olmayan (v0.8.35 öncesi) checkpoint ayarları sabit
  bloklarla (`units_per_block = 4`, `max_seq_len = 16384`) yüklenir.
- **Parametre:** 300M 297,71M → 300,34M, pilot 23,46M → 24,12M (yalnızca blok düzeyindeki iki
  projeksiyon büyüdü). Sabit bloklu karşılaştırma pilotu için `configs/pilot-fixed.toml` eklendi.
- **Ölçümler:** Proje belgelerinde metin baytı başına 1,20 konum (blok başına ~20 bayt); kısa
  kelimeli metinde 1,44. Düzenleme ~22 MB/s, `document_length` ~39 MB/s (CPU). Hesap (konum
  başına → metin baytı başına, ×1,2): 300M 27,2M → ~25,9M (−%5), 20M 3,36M → ~3,6M (+%7).
- **Batch ve adımlar:** `"auto"` batch artık bayt değil blok sayar: GPU ve adım başına ~16 bin blok
  (iki modda aynı dizi sayısı). `steps = "auto"` dolgu oranını eğitim verisinden ölçer (yoksa 1,2):
  pilot ~6.200 adım (sabit ~7.800), 300M ~22 bin (sabit ~27 bin).
- **Tanı:** Kelime sınırlı modelde blok tanısı 24 konumu, kelime başlarının blok başındaki payını ve
  blok başına dolu konumu raporlar; tahmini kazanç yalnızca sabit bloklu modelde hesaplanır. Kelime
  başı tespiti aradaki dolguları atlar.
- **Testler:** Nedensellik, paketli belge eşdeğerliği, önbellekli üretim = önbelleksiz forward (dolgu
  konumları dahil, tekli ve toplu) iki modda çalışıyor; düzen kuralı, SFT, değerlendirme, otomatik
  batch ve yapılandırmalar için yeni testler.
- **Belgeler:** README'ler, mimari, tokenizer, eğitim, pilot, yapılandırma, çıkarım, değerlendirme,
  veri ve betik belgeleri önce kelime sınırlı blokları, sonra sabit modu anlatıyor. `mimari.svg` ve
  `bayt-girdisi.svg` diyagramları iki modu gösterecek şekilde yeniden çizildi. PLAN'daki dört eski
  tutarsızlık (bağlam satırı, aşama listesindeki "16×", kod aşamaları tablosu, yarım kalan MTP
  cümlesi) düzeltildi.

### Eğitim kaybı: 10 adımlık ortalama, her adımın kaydı, üç çizgili grafik (v0.8.36, 30 Aralık 2026)

- **Sorun:** v0.8.32'de adım içi GPU beklemeleri kaldırılınca kayıp 10 adımda bir okunmaya başladı;
  çubuk ve `log.jsonl` o 10 adımın yalnızca son adımının kaybını gösteriyordu. Değer tek adıma bağlı
  ve gürültülüydü, aradaki 9 adım kayda geçmiyordu. Gradyan normunda da yalnızca son adım yazılıyordu.
- **Karar:** Güncelleme sıklığı (10 adım) ve GPU'dan okuma sayısı aynı kaldı; değişen gösterilen değer.
  - Çubuktaki ve `log.jsonl`'daki `loss` ve `bpb` son 10 adımın ortalaması.
  - Yeni `losses` alanı o 10 adımın tek tek kayıplarını tutar. Ayrı dosya ya da her adıma bir satır
    yerine liste seçildi: satır sayısı aynı, 300M için toplam birkaç yüz KB.
  - `grad_norm` adımların ortalaması, yeni `grad_norm_max` en büyük değeri. Ortalama sıçramaları
    yumuşattığı için en büyük değer de yazılıyor. fp16'da GradScaler'ın atladığı taşan adımların
    normu `inf` olduğundan ikisine de katılmaz (penceredeki her adım taştıysa `null`).
  - Her checkpoint kaydından önce o ana kadarki adımlar kısa bir satır olarak yazılır. Böylece `q`
    ile durdurma ya da checkpoint'ten sonra bağlantının kopması durumunda devam edilince her adım
    kayıtta tam bir kez bulunur; önceden 10'un katı olmayan bir adımda alınan checkpoint'in
    öncesindeki adımlar kayıttan düşebiliyordu.
- **Grafik:** `curves.png`'nin sol panelinde alttan üste üç çizgi: her adım (açık gri), her adımdan
  hesaplanan SMA (turuncu, kalın) ve 10 adımlık ortalama (mavi, ince, çubuktaki değer). SMA
  penceresi son adımın %1'i (alt sınır yok, en az 1 adım): kelime sınırlı pilotta 62, sabit bloklu
  pilotta 78, 300M'de ~217 adım. Her eğitim kendi uzunluğuna göre aynı oranda yumuşar. Eski
  kayıtlarda gri çizgi atlanır; SMA kayıttaki değerlerden adım sayısıyla ağırlıklandırılarak
  hesaplanır (10'un katı pencerelerde her adımın SMA'sına eşittir).
- **Bağımlılık:** matplotlib `dev` grubuna eklendi; önceden CI'da kurulu olmadığı için grafik
  testleri çizim yapmadan geçiyordu.

### Ara örneklerde her isteme ayrı tohum (v0.8.37, 30 Aralık 2026)

- **Sorun:** Eğitim sırasındaki altı örnek istemin hepsi aynı tohumla (1234) üretiliyordu; her
  `complete` çağrısı aynı rastgele sayı dizisiyle başlıyordu. Benzer bir bağlama gelen metinler aynı
  baytları seçip birbirine yapışıyordu. Kelime sınırlı pilotun (v0.8.35) 1250. adımında iki İngilizce
  örnek bayt sınırında aynı 17 baytla ("the other inventi") bitti; Türkçe örneklerde "…üretim evre"
  gibi sonlar adımlar boyunca tekrarlandı. Örnekler modelin gerçekte olduğundan az çeşitli
  görünüyordu; eğitim, kayıp ve BPB etkilenmiyordu.
- **Karar:** İstem `i`, `1234 + i` tohumunu kullanır. Aynı istem her adımda aynı tohumla üretildiği
  için adımlar arası karşılaştırma korunur.
- **Kapsam dışı:** `complete_batch` her satıra aynı tohumu vermeye devam eder; toplu üretimin tekli
  üretimle birebir aynı olması belgelenmiş bir garanti. `generate.py --prompt-file` bu yüzden hâlâ
  her isteme aynı tohumu verir.

### PLAN: 2. aşama yalnızca kelime sınırlı pilot (30 Aralık 2026)

- 2. aşama artık kelime sınırlı bloklarla pilot eğitimini kapsıyor ve tamamlandı olarak işaretlendi:
  pilot v2 6.242 adım eğitildi ve yayınlandı (`mozaik-20m-v2`), doğrulama BPB'si TR 2,158 · EN 1,866 ·
  toplam 2,077.
- Sabit bloklu karşılaştırma pilotu 2. aşamanın parçası değil; "Kelime sınırlı bloklar" bölümünde
  açık iş olarak kalıyor ve sonraya bırakıldı.

### İngilizce mimari diyagramı (31 Aralık 2026)

- `docs/assets/mimari.en.svg` eklendi: `mimari.svg`'nin etiketleri İngilizceye çevrilmiş hali (düzen,
  renkler ve sayılar aynı). `README.en.md` artık bunu gösteriyor; `README.md` Türkçe diyagramda kaldı.
- Türkçe diyagram değişirse İngilizcesi de aynı şekilde güncellenmeli.

### Colab'da üstü çizili notebook yazıları (1 Ocak 2027)

- **Sorun:** Colab'ın markdown işleyicisi iki `~` arasındaki metni üstü çizili gösteriyor. "Yaklaşık"
  anlamındaki `~` aynı paragrafta ikinci bir `~` ile eşleşince (ör. "~1 M bayt … (~27 bin)") aradaki
  metin çiziliyordu. GitHub'ın işleyicisi daha katı eşleştirdiği için `.md` belgeleri etkilenmiyor
  (18 dosyada denendi, çizili metin yok).
- **Düzeltme:** Notebook'ların markdown hücrelerindeki `~` işaretleri `\~` olarak yazıldı; Colab'da ve
  GitHub'da yine `~` görünür. `tests/test_notebooks.py` kaçırılmamış `~` kalmadığını denetler.
- **Eski sayılar:** `base_train.ipynb` hâlâ sabit blokların değerlerini yazıyordu (adım başına
  "~1 M bayt", "~27 bin" adım). Ayarlarla uyumlu hale getirildi: adım başına 60 dizi (~1,2 M metin
  baytı), ~22 bin adım.

### Colab'da veri hücresi ikinci kez çalışınca indirme çöküyordu (v0.8.38, 1 Ocak 2027)

- **Sorun:** Base notebook'unda veri hücresi, bütün kaynaklar için `AttributeError: module '__main__'
  has no attribute '__spec__'` verip durdu. IPython `%run` aynı betiği aynı çekirdekte ikinci kez
  çalıştırınca `__main__` modülünün içini temizliyor ve `__spec__` kayboluyor. `multiprocessing`
  yeni süreç başlatırken (forkserver / spawn) bu özniteliği okuyor. İndirme her kaynağı ayrı bir
  alt süreçte, işleme de işçi süreçlerde yaptığı için hücreyi yeniden çalıştırmak (hata mesajının
  önerdiği gibi) aynı oturumda hep bu hataya düşüyordu. IPython 9.19 ile yeniden üretildi: ilk
  `%run` çalışıyor, ikincisi çöküyor.
- **Düzeltme:** `mozaik.data.parallel.process_context()` eksik `__spec__`'i ilk `%run`'daki değeri
  olan `None` ile geri koyup forkserver (yoksa spawn) bağlamını döndürüyor. İndirmenin alt süreci ve
  işlemenin işçi havuzu bunu kullanıyor. IPython'da üç kez art arda `%run` ile denendi; test, IPython'un
  bıraktığı `__main__`'i taklit ediyor.

### Colab'da durdurulan betikler belleği bırakıyor (v0.8.39, 1 Ocak 2027)

- **Sorun:** Colab'da betikler `%run` ile notebook çekirdeğinin içinde çalışıyor. ■ ile durdurulan
  bir betikte yakalanmayan `KeyboardInterrupt`'ı IPython hata kaydı olarak saklıyor. Kayıt, kesilen
  fonksiyonların bütün değişkenlerini bellekte tutuyor; `gc.collect()` işe yaramıyor. IPython 9.19'da
  ölçüldü: ~840 MB veri tutan bir betik durdurulunca RAM bu kadar yüksek kaldı, normal bitişte geri
  verildi. Veri işlemede tekrar ayıklama anahtarları, üretim ve sohbette model böyle kalıyordu;
  aynı oturumda yeniden çalıştırmak eski ve yeni veriyi birlikte tutup RAM'i doldurabilirdi. Eğitim
  ■'i döngü içinde zaten yakalıyordu, ama PyTorch'un önbelleğindeki GPU belleği boşaltılmıyordu.
- **Düzeltme:** `mozaik.cli.stop_cleanly` notebook'ların çalıştırdığı betiklerin `main`'ini sarar
  (indirme, işleme, eğitim, değerlendirme, üretim, sohbet). Durdurma yakalanır, `gc.collect()` ve
  `torch.cuda.empty_cache()` çağrılır (normal bitişte de), betik `durduruldu` yazıp 130 koduyla çıkar.
  `SystemExit` yakalama bloğundan sonra fırlatıldığı için kesintiyi bağlam olarak taşımaz. Aynı
  ölçümde RAM, PyTorch'un kendi yükü olan taban düzeyine döndü (~535 MB; sarmalayıcısız 1.376 MB).
- **Neden 130:** Sıfırdan farklı kod `set -e` kullanan bash betiklerini durdurur; sıfırla çıkılsaydı
  indirme durdurulunca işlemeye geçilirdi.
- **Terminalde** sorun yoktu: her betik ayrı süreç, bittiğinde işletim sistemi bütün belleği alır.

### İndirmede kaynak çubuğu Colab'da canlı (v0.8.40, 1 Ocak 2027)

- **Sorun:** Ön eğitim indirmesinde her kaynak bellek için ayrı bir süreçte iniyor ve kaynağın
  çubuğu da orada çiziliyordu. Alt süreçte tqdm notebook'ta olduğunu bilmediği için çıktıyı düz
  akış sayıyor, çubuğu 30 saniyede bir yazıyordu. Jupyter çekirdeğinde `%run` ile ~3 saniyelik
  bir indirmede hücreye tek kare (%0) geldi; Colab'da alt süreç çıktısının görünüp görünmediği de
  çekirdeğe bağlıydı.
- **Düzeltme:** Alt süreç yalnızca inen baytları ortak bellekteki bir sayaca (`RawValue`) yazar;
  çubuğu ana süreç çizer ve sayacı yarım saniyede bir okur. Aynı ölçümde hücreye yarım saniyede
  bir güncellenen çubuk geldi. Alt süreç öldürülürse (ör. bellek yetmezse) çubuk yine kapanır.

### Alt süreçli indirmede durdurma ve hata satırları; CI'da demo testleri (v0.8.41, 1 Ocak 2027)

v0.8.40'taki çubuk sorunu gibi başka sessiz bozulmalar arandı. Bulunan üçü:

- **■ indirmeyi durdurmayabiliyordu (v0.8.17'den beri):** Kaynak alt süreçte inerken durdurma
  sinyali yalnızca çekirdeğe giderse ana süreç, alt süreç kaynağı bitirene kadar bekliyordu
  (Jupyter çekirdeğinde 90 saniyede durmadı; gerçek bir kaynakta saatler). Sinyal bütün süreç
  grubuna gidince 0,1 saniyede duruyordu; Colab'ın hangisini yaptığı buradan bilinemedi. Artık
  ana süreç durdurulunca alt süreci kendisi kapatır ve yarım `.part` dosyasını siler; iki durumda
  da 0,1 saniyede duruyor.
- **Anlık hata satırı alt süreçte yazılıyordu (v0.8.17'den beri):** `HATA <kaynak>: …` Colab'da
  görünmeyebiliyordu; sondaki özet nedenleri yine gösteriyordu. Artık satırı ana süreç yazar.
- **Demo testleri CI'da hiç çalışmıyordu (v0.8.23'ten beri):** CI gradio'yu kurmadığı için 9 demo
  testi atlanıyordu. Demo sağlamdı (gradio ile 9'u da geçti); CI artık `demo` paketini de kurar.

Sorunsuz bulunanlar: veri işlemenin çalışan süreçleri (çubuk ana süreçte, durdurulunca sıradaki
işler iptal), ■ sonrası notebook hücresi (`%run` hücrenin kalanını çalıştırıyor, bu eskiden de
böyleydi; eksik veri kontrolü eğitime geçirmiyor), giriş kutusundan `q`, geçmişte silinen 17 test
(hepsinin yerine yenisi var ya da bilinçli kaldırıldı), blok düzeni kaydedilmemiş eski
checkpoint'ler (`fixed` yükleniyor), tanımlanıp kullanılmayan seçenek yok, torchrun testi var.

### Model 300M → 150M, veri ~26,7 → ~13,5 milyar bayt (v0.8.42, 1 Ocak 2027)

- **Karar:** Ana model Mozaik-150M oldu (hesap bütçesi). Yalnızca global transformer küçüldü: d
  1.024 → 768, 24 → 20 katman, 16 → 12 head (KV 4, head boyutu 64), MLP 2.816 → 2.048 (8/3 × d).
  Encoder ve decoder aynı. Parametre **153,65M** (sabit bloklarla 151,68M); global transformer
  270,59M → 125,86M. Preset `mozaik-300m` → `mozaik-150m`, dosyalar `mozaik-150m-{base,sft}.toml`,
  HF repo adları `Mozaik-150M-Base` / `Mozaik-150M-Chat` (henüz yok). `MozaikConfig` varsayılanları
  da 150M oldu.
- **Neden bu şekil:** 20 × 768 (153,65M), 18 × 768 + MLP 2.304 (151,68M) ve 16 × 896 (162,75M)
  denendi. 20 katman daha derin ve 150M'e yakın; MLP 2.048 SwiGLU'nun olağan 8/3 oranı.
- **Hesap** (dikkat skorları hariç, `FlopCounterMode`; 300M'de belgedeki 21,6M / 27,2M aynı
  yöntemle tuttu): konum başına ~15,4M (sabit ~18,1M), metin baytı başına ~18,5M (sabit ~18,1M).
  Kelime sınırlı bloklar 150M'de ~%2 **daha pahalı** (300M'de ~%5 ucuzdu): global pay küçülünce
  dolgunun yerel maliyeti ağır basıyor. Eşitlikte yine `"word"`; fark önemsiz. Ön eğitim ~1,50×10¹⁸
  FLOP (eskinin ~%37'si). MTP başlığı eğitim hesabının ~%10'u (sabit ~%8,5; 300M'de ~%7).
- **Veri:** parametre başına ~90 bayt → ~13,5 milyar bayt (gerçekte ~88). Orantılı küçültme yerine
  en kaliteliler kaldı: 14 kaynak, ~11,65 GB benzersiz, %50,03 TR. Türkçeden Havadis, ForumSohbetleri,
  TeknoYazilar, GeziNotlari, BILGE-Synthetic-Stories ve tarifler çıktı; FineWeb2-HQ 4,7 → 2 GB,
  BILGE-Synthetic-Math 2 → 1 tur. İngilizcede beş kaynak kaldı, tek tur, toplam 6,75 GB. İşlenmiş
  veri artık Drive'ın ücretsiz 15 GB'ına sığıyor.
- **Pilot karışımı donduruldu** (`Source.pilot_weight`): ağırlıklar ana karışımdan gelseydi pilot
  verisi değişirdi; bekleyen sabit bloklu pilot v2 ile aynı veriyi görmeli. Pilot yine 20 kaynak.
- `get_sources(..., target)` hedefin kullanmadığı kaynağı adıyla istenirse reddeder; `process.py`
  eski, daha büyük base indirmesindeki kullanılmayan ham dosyaları not düşüp atlar.
- Kimlik setinde "yaklaşık 300 milyon parametre" → 150 milyon.
- Adım sayısı ~22 bin → ~11 bin (sabit ~14 bin); KV önbelleği ~25 → ~21 MB; bf16 dosya ~307 MB.

## 2027-01-01 — Eğitim ve veri akışı (v0.9.0)

- Uzun belgelerin eğitim karışımını kaydırmasını önlemek için örnekleyici her kaynaktan
  tüketilen metin baytlarını izliyor. Tur sırası süreçler arasında paylaşılıyor.
  Kaynak, tur, belge içi konum ve soğuma durumu artık eğitim kaydında saklanıyor.
- Base eğitiminde global hedef 60 dizi. SFT için ilk hedef güncelleme başına 65.536 asistan
  baytı. Otomatik adım tahmini ile gerçek bayt bütçesi ayrı tutuluyor. Doğrulama BPB'si
  süreçler arasında toplanıyor. Metin, hedef ve dolgu hızları ayrı izleniyor.
- AMP altında belge sınırlarında geçmişi sıfırdan hesapladık. Kayıp ve gradyan
  denetimini güncellemeden önce tüm süreçlerde yapıyoruz. Sonlu olmayan veya boş hedefli
  güncellemeler ilerleme sayacına katılmıyor. Varsayılan durma eşiği art arda üç ret.
- Eş boyutlu Muon matrisleri birlikte işleniyor. CE ve z kaybı normalizasyonu paylaşıyor.
  Ön yükleme birikim içinde sınırlı. EMA, kademeli bağlam, belge bazlı dikkat, ek aktivasyon
  hesaplama, profil, mikro batch ölçümü, öğrenme oranı taraması ve asenkron kayıt isteğe bağlı.
- Tek dosya üzerinden son kaydı yayımlamak için sabit bağlantı veya JSON işaretçisi kullanılıyor.
  Model yüklenirken bellek eşleme tercih ediliyor. Kısıtsız pickle yükleme yedeği kaldırıldı.
- Ham veride sürüm ve tohum sabitleme, sıkıştırılmış parçalar, SHA-256 kontrolü, yeniden deneme
  ve paralel indirme eklendi. Sıralı kaynaklarda önceki kayıtların sırası yeniden okunarak
  doğrulanıyor. Ön eğitimde tamamlanan kaynakların işlenmesi indirmeyle örtüşebiliyor.
- Hazırlamada SQLite tekrar dizini ve bellek bütçeli kuyruk kullanılıyor. Sözcük sınırları
  önceden hesaplanıyor. Belge ve blok dizinleri ile SFT örnekleri diskten eşleniyor.
  Kısmi yenileme diğer kaynakları koruyor. Kimlik örnekleri yalnızca eğitim kümesinde.
- Küçük CPU testleri ve iki süreçli Gloo denemesi yapıldı. GPU'da uzun eğitim, gerçek veri
  indirme ve karşılaştırmalı performans ölçümü yapılmadı. Kullanım ve eski kayıtlardan geçiş
  [optimizasyon kılavuzunda](docs/egitim/optimizasyon.md).

### Python 3.11 / 3.12 `zstandard` okuma düzeltmesi (v0.9.1, 1 Ocak 2027)

- **Sorun:** Python 3.14'te `compression.zstd.open(..., "rb")` satır yinelemesini desteklerken,
  Python 3.11 ve 3.12'de kullanılan `zstandard.open(..., "rb")` ham `ZstdDecompressionReader`
  döndürdüğü için `read_parts` içindeki satır okuma (`for i, line in enumerate(f)`) CI'da
  `io.UnsupportedOperation` ile başarısız oluyordu.
- **Düzeltme:** `mozaik.data.parts._open`, `zstandard` yedeğinde ikili okuma akışını
  `io.BufferedReader` ile sarar. `tests/data/test_streaming.py`'ye yedek yolu Python 3.14'te de
  sınayan regresyon testi eklendi.
