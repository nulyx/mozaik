# Seslem Mimarisi

## Akış

```
metin
  → hece tokenizer          (8.192 hece)
  → hece gömmesi            (d=512)
  → nedensel CNN encoder     (8 hece → 1 blok, 1.024 blok)
  → global transformer       (1.024 pozisyon, d=1024)
  → yerel decoder            (blok başına 8 hece)
  → hece olasılıkları
```

## Parçalar

| Parça | Ayar | Parametre |
|---|---|---|
| Hece gömmesi | 4.096 × 512 | ~2M |
| Encoder CNN | 3 katman, d=512, çekirdek 5, 8× → 1.024'e projeksiyon | ~5M |
| Global transformer | 24 katman, d=1024, 16 head (4 KV), SwiGLU 2816 | ~270M |
| Yerel decoder | 4 × (causal CNN + MLP), d=512 | ~15M |
| Çıkış katmanı | Gömmeyle paylaşımlı | 0 |

## Nedensellik (sızıntı olmaması için)

- Encoder CNN nedenseldir: blok k yalnızca kendi ve önceki hecelerini görür.
- Global transformer'ın blok k çıktısı, blok k+1'in hecelerini tahmin etmek için kullanılır.
- Yerel decoder'da her pozisyon yalnızca kendinden önceki gerçek heceleri görür.

## Yerel decoder

Her pozisyonun girdisi:

1. Önceki gerçek hecenin gömmesi (bir adım kaydırılmış; önceki bloğun son heceleri dahil)
2. Global transformer'dan gelen blok özeti (8 pozisyonun hepsine aynı vektör eklenir)
3. Konum gömmesi (bloktaki sıra, 0–7)

Ardından causal CNN → MLP → softmax.

- Eğitim: gerçek heceler bilindiği için 8 pozisyon tek geçişte, paralel.
- Üretim: aynı ağ adım adım; büyük model 8 hecede bir çalışır.

## Blok hizalaması

- Belge sonu (EOS) blok ortasına gelirse bloğun kalanı PAD ile doldurulur, PAD kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar.
- Eğitim dizileri her zaman 8'in katıdır.

## Yarım blok (üretim)

Girdi 8'in katı değilse son blok yarım kalır. Örneğin 8.195 hece = 1.024 tam blok + 3 hece.

1. Global transformer yalnızca tam blokları işler; son tam bloğun çıktısı, yarım bloğun özeti olur.
2. Yerel decoder yarım bloktaki 3 bilinen heceyi girdi olarak alır (eğitimdeki gibi) ve 4.–8. heceleri üretir.
3. Blok tamamlanınca encoder'dan geçer ve global transformer bir adım ilerler.

Bu yüzden üretimde PAD eklemeye gerek yoktur.

## Bilinmeyen içerik

1. Hece sözlükte varsa → tek token
2. Hece sözlükte yoksa → harflerine bölünür
3. Karakter sözlükte yoksa → UTF-8 baytlarına bölünür

Tokenler yan yana eklenince orijinal metin birebir geri gelir.
