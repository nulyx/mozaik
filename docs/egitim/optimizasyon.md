# Eğitim ve veri optimizasyonları · 0.9.0

## Başlangıç ve sürüm geçişi

Önceki sürümün eğitim kaydı yeni örnekleyicinin konumlarını içermez. Model ağırlıklarını
kullanmak için yeni bir çıktı dizininde `--init eski.pt --no-resume` ile başlayın. Bu işlem
optimizer ve öğrenme oranı programını sıfırlar. Eski ham `.jsonl.gz` dosyaları okunabilir.
Blok dizinleri, içerik özetleri, yeni dil ağırlıkları ve SFT ayrımı için ham veriyi yeni bir
`--data-dir` altında tekrar işleyin. Karşılaştırmalı pilotlarda aynı sürümü ve veri raporunu kullanın.

## Az bellekle veri hazırlama

8 GB RAM için ilk denemede bir indirme süreci ve bir temizleme işçisi önerilir.
Bir kaynağın belleğini kütüphaneler, satır boyutları ve işletim sistemi de etkiler.
Aşağıdaki seçenekler kesin bir süreç belleği sınırı koymaz.

```bash
python scripts/data/download.py --target pilot --download-workers 1 --max-ram-gb 2 --part-mib 32
python scripts/data/process.py --target pilot --workers 1
```

Ham veri hazırlama `pip install -e ".[data]"` gerektirir. İnternet bağlantısı olan daha
büyük makinede indirme ve işlemenin örtüşmesi için şu komut kullanılabilir.

```bash
python scripts/data/download.py --target base --download-workers 2 --part-mib 64 \
  --compression zstd --compression-level 1 --adaptive-overfetch --process-to data/base
```

- Varsayılan tek indirme işçisi ve gzip düzey 1. `--download-workers` üst sınırdır.
  Kullanılabilir bellek ve isteğe bağlı `--max-ram-gb` eşzamanlılığı sınırlar.
  `--process-to` tamamlanan ön eğitim kaynaklarını seçim sırasıyla tek işçide işler.
  Başarısız kaynak varsa komut hata döndürür. Eksik veriler tamamlanmadan eğitime geçmeyin.
- `--part-mib` sıkıştırılmamış JSONL parçasının hedefidir. Son belge bütünüyle yazılır.
  Parçalar SHA-256 ile doğrulanır. `progress.json` ara konumu, `manifest.json` tamamlanan
  sürümü, parça listesini, veri kaynağının revizyonunu ve tohumu saklar.
  Devam ederken atlama desteklemeyen akışlarda eski satırlar yeniden okunup sırası doğrulanır.
  Tamamlanan parçalar yeniden sıkıştırılmaz. `--force` kaynağı baştan kurar.
- `--timeout 60` Hub zaman aşımı ayarıdır. `--retries 3` geçici bağlantı hatalarında,
  HTTP 429 ve belirli sunucu hatalarında artan aralıklarla yeniden dener.
  Bozuk JSON satırları `rejected.jsonl` dosyasına yazılır. Parça özeti uyuşmazsa işleme durur.
- `--adaptive-overfetch` ön eğitimde ilk parçanın temizlik kabul oranına göre ham hedefi
  ayarlar. Örnek en çok yaklaşık 4 MiB, katsayı en fazla 3. Kaynaklar arası tekrarların
  etkisi sonradan belli olur. Sabit katsayı seçeneği `--overfetch` ile verilir.
- İndirme hızı Hub kaynaklarında `download.json` içinde, kabul edilen bayt hızı
  `<kaynak>.speed.json` içinde yer alır. Süreler veri kimliğine katılmaz.
- İşleme kuyruğunun hedefi kullanılabilir belleğin 1/32'si, en az 8 ve en çok 256 MiB.
  Metin boyutu ve görev sayısı birlikte sınırlanır. Belge konumları doğrudan diske yazılır. Geçici SQLite tablosu tam eşleşmeyi
  denetler. Kaynak başına `.hash` dosyası kabul edilen belge başına 16 bayt saklar.
  Tek kaynağı tekrar işlerken diğer kaynakların eğitim ve doğrulama anahtarları da yüklenir.
- `.bin` metin, `.idx` belge konumu, `.blocks` varsayılan düzende blok başına bir bayt
  doluluk, `.bidx` belge başına blok konumudur. Dizinler bellek eşlemelidir. Başka blok
  ayarlarında sınırlar yeniden hesaplanır. Uzun belgelerin geçici indeksleri 64 KiB
  parçalarla oluşturulur. Bir belgenin çıktı dizisi yine belge boyutuyla büyür.
- SFT'de JSONL yanında `.ids`, `.mask` ve `.offsets` üretilir. Varsayılan şablon ve düzende
  kodlanmış veriler diskten bellek eşlemeli okunur. Diğer ayarlarda JSONL kullanılır.
  Kimlik örnekleri yalnızca eğitime eklenir. Kısmi işlem diğer kaynakları korur ve ayrımı
  yeniden yapar. Çalışan eğitimin veri klasörünü değiştirmeyin.

## Eğitim profilleri

Aşağıdaki seçenekler eğitim makinesinde kullanılabilir. CPU testleri GPU hızı veya
VRAM yeterliliği hakkında sonuç vermez.

```bash
python scripts/base/train.py --micro-batch benchmark --target-global-sequences 60 --profile
python scripts/pilot/train.py --lr-candidates 0.0002 0.0003 0.0004 0.0006 --lr-trial-steps 100
```

`--lr-candidates` yeni eğitimde adayları aynı tohum ve başlangıçla sırayla dener.
Doğrulama BPB'si en düşük sonlu adayı seçer, sonuçları `lr_trials.json` içine kaydeder
ve ana eğitimi başlatır. Doğrulama verisi gereklidir. Ara denemelerin ağırlıkları saklanmaz.

| TOML anahtarı | İşlev |
|---|---|
| `target_global_sequences` | Base için 60. `grad_accum="auto"` ise GPU sayısı ve mikro batch'e göre en yakın pozitif biriktirme sayısı seçilir. |
| `target_assistant_bytes` | SFT için 65.536. Paket başına ortalama asistan metnine göre biriktirme hesaplanır. `--grad-accum` tek başına verilirse bu hedef kapanır. |
| `schedule_by_bytes`, `warmup_bytes` | Base'de otomatik adım sayısıyla gerçek metin baytı bütçesi kullanılır. SFT'de hedef açıkken asistan baytları sayılır. Son güncelleme bütçeyi aşabilir. Isınma bütçesi verilmezse tahmini adım oranı kullanılır, üst sınır %20. Açık `--steps` adım programı seçer. |
| `micro_batch="benchmark"`, `target_vram_usage` | CUDA'da 1–32 arasında ikinin kuvvetlerini sıfır öğrenme oranıyla dener. Varsayılan hedef %85. Süreçler en küçük uygun değeri kullanır. CPU'da 1. Gerçek DDP, EMA ve derleme maliyetleri değişebilir. |
| `prefetch_batches` | Base ve SFT'de 1. Biriktirme adımı içinde sıradaki mikro batch hazırlanır. CUDA'da sabitlenmiş bellek ve ayrı aktarım akışı kullanılır. 0 kapatır. |
| `max_consecutive_skips`, `spike_factor` | Sonlu olmayan kayıp veya gradyan ve boş hedef durumunda güncelleme reddedilir. Üç ardışık redden sonra durur. Eşik 0 ise sıçrama filtresi kapalıdır. Örneğin 8 ile on adımdan sonra normun hareketli ortalamasının sekiz katı sınır olur. |
| `muon_batch` | Aynı şekilli en çok 4 matris birlikte işlenir. Newton-Schulz, CUDA hesaplama yeteneği 8 ve üstünde BF16, diğerlerinde FP32 kullanır. |
| `checkpoint_unit`, `checkpoint_global_every` | Birim katmanlarını ve her N'inci global katmanı geri geçişte yeniden hesaplar. Varsayılan kapalı. Bayt katmanları için `gradient_checkpointing` ayrı çalışır. |
| `async_checkpoint` | Varsayılan kapalı. Açılırsa bir CPU kopyası arka planda diske yazılır. Ek RAM gerekir. |
| `profile` | CUDA zamanlarını ölçmek için senkronizasyon ekler. Kapalıyken süreler ana süreçte geçen zamanı gösterir. |
| `variable_attention` | Deneysel. Her belgeyi ayrı nedensel SDPA çağrısında işler. Yoğun belge maskesini kaldırır. Kısa belgelerde çağrı maliyeti artabilir. `compile` ile birlikte kullanılmaz. |
| `progressive_context` | Deneysel ön eğitim. Bütçenin ilk %30'unda bağlamın dörtte biri, sonraki %30'unda yarısı ve kalanında tam bağlam. Biriktirme buna göre artırılır. |
| `ema_decay` | 0 kapalı. Örneğin 0,999 ile doğrulama, örnekleme ve son model için hareketli ağırlık ortalaması kullanılır. Eğitim kaydı iki ağırlık kümesini de saklar. |

## Doğrulama ve kesintiler

- Her kaynak için aynı turdaki ortak permütasyon GPU süreçlerine paylaştırılır. Her etkin
  kaynakta süreç sayısı kadar belge gerekir. Bayt bütçesi uzun vadede dengelenir. Tek
  batch'in oranı ve her belgenin görülme sayısı değişebilir.
- Veri kimliği kaynak raporu, dosya içerikleri, tohum, paketleme ve bağlam ayarlarını kapsar.
  Yeni eğitim kayıtları GPU sayısı değişince reddedilir. Devamda süreç başına tur konumları,
  ağırlıklar, soğuma durumu ve kısmi belge konumu yüklenir. SFT turu ve tur içi konumu
  tüketilen mikro batch sayısından hesaplanır.
- `step_XXXXXX.pt` bir kez yazılır. Uygun dosya sisteminde `last.pt` aynı dosyaya sabit
  bağlantıdır. Diğerlerinde `latest.json` en son dosyayı gösterir. Taşınabilir kullanım
  için `--resume auto` seçin. Model ve optimizer boyutuna göre boş disk kontrol edilir.
  `.pt` yüklerken tensörler mümkünse dosyadan bellek eşlemeli okunur. Yükleyici yalnızca
  `weights_only=True` ile açılabilen kayıtları destekler.
- `log.jsonl` alanları arasında `text_bpb`, `text_bytes_per_s`, `positions_per_s`,
  `targets_per_s`, `tr_bytes`, `en_bytes`, `padding_ratio`, `assistant_bytes`, `conversations`,
  `clip_ratio`, `skipped_updates` ve `profile` vardır. Süreler veri bekleme, ileri geçiş,
  geri geçiş, optimizer ve ara kayıt için ayrılır. Asenkron kayıtta süre kopyalama ve
  kuyruğa alma maliyetini kapsar. Bellek değerleri süreç başınadır.
- Doğrulama süreçlere bölünür. `summary.total` gerçek doğrulama baytlarıyla ağırlıklandırılır.
  `validation_bpb.mixture` başlangıç karışımını, `validation_bpb.balanced` kaynak başına
  eşit ağırlığı kullanır. Eski `bpb` alanı özel hedefler dahil eğitim kaybından hesaplanır.
  Karşılaştırma için gerçek baytları sayan `text_bpb` kullanın.
