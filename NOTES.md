# NOTES.md — Konteks Proyek CASME II × FaceSleuth-R

> Dokumen ini adalah jembatan konteks. Dibuat agar siapa pun (termasuk Claude Code)
> bisa melanjutkan proyek tanpa kehilangan keputusan & temuan yang sudah dibangun.
> Baca dari atas ke bawah sebelum mengubah kode apa pun.

---

## 1. Tujuan proyek

- **Tugas riset dosen** (BUKAN skripsi). Tujuan utama: **mencapai skor setinggi mungkin**
  (ACC, UAR, UF1) pada micro-expression recognition (MER) di dataset **CASME II**.
- **Tidak ada batasan metode** — bebas pakai pendekatan apa pun asal hasil tinggi.
  Target ambisius: 90%+ (lihat catatan realisme di bagian 8).
- Titik awal metodologi: paper **FaceSleuth-R** (arXiv 2506.02695, preprint 2025),
  tapi kita bebas menyimpang/mengganti demi hasil.

---

## 2. Keputusan desain yang SUDAH FINAL (jangan diubah tanpa alasan kuat)

Keputusan ini diambil sadar setelah membaca literatur & memverifikasi ke paper.
Mengubahnya = mengubah definisi eksperimen, jadi harus dengan alasan eksplisit.

| Keputusan | Pilihan | Alasan |
|---|---|---|
| Skema label | **Estimated Emotion** (bukan Objective Class) | Mayoritas literatur 5-class pakai emotion; lebih mudah dibandingkan |
| Jumlah kelas | **5-class**: happiness, disgust, surprise, repression, others | Protokol standar CASME II |
| fear & sadness | **DIBUANG** (bukan digabung) | fear=2, sadness=7 terlalu sedikit untuk LOSO; praktik standar (lihat From Macro to Micro, Adaptive Fusion) |
| Total sampel | **246** (dari rilis 255) | Setelah buang 9 sampel fear+sadness |
| Protokol evaluasi | **LOSO** (Leave-One-Subject-Out), 26 fold | Standar MER; cegah subject bias |
| Cara hitung metrik | **Gabungkan SEMUA prediksi 26 fold, baru hitung sekali** | BUKAN rata-rata per-fold. Adil untuk fold timpang (sub21/22 cuma 2 sampel) |
| Metrik utama | **UF1** (+ UAR, ACC pelengkap) | Adil antar-kelas pada data timpang |
| Apex kosong | **Titik tengah onset-offset** | Hanya 1 sampel terdampak |
| Input motion | **Optical flow TV-L1 onset→apex**, 3-channel (x, y, magnitude) | Paper tak merinci input motion stream; ini konvensi MER. Flow disimpan ke disk di Fase 2 |
| Input appearance | **onset RGB + apex RGB = 6-channel**, dinormalisasi ImageNet | Sesuai deskripsi paper (concat onset+apex). Flow TIDAK dinormalisasi ImageNet |
| Loss | **Weighted cross-entropy** (bobot inverse-frequency, dihitung per-fold dari train saja) | Lawan ketimpangan; selaras dengan UF1/UAR |

### Distribusi kelas final (246 sampel)
```
others     99
disgust    63
happiness  32
repression 27
surprise   25
```
Ketimpangan per-subjek EKSTREM: sub17=34 sampel, sub21=sub22=2 sampel.
Konsekuensi: metrik per-fold sangat berisik → makanya kita gabungkan dulu baru hitung.

---

## 3. Struktur folder & file

```
casmeII-facesleuth-r/
├── dataset/                      # data mentah (read-only)
│   ├── Cropped/sub01../sub26/<CLIP>/reg_img{N}.jpg   # frame, N TANPA zero-pad
│   ├── CASME2-coding-20140508.xlsx
│   └── CASME2-ObjectiveClasses.xlsx
├── data/                         # turunan
│   ├── manifest_5class.csv       # output Fase 1 (+ kolom flow_path dari Fase 2)
│   ├── flow/sub{XX}/{clip}.npy   # optical flow 3-channel tersimpan
│   └── flow_preview.png
├── src/
│   ├── config.py                 # SUMBER KEBENARAN semua path & konstanta
│   ├── build_manifest.py         # Fase 1: filter 5-class, verifikasi path
│   ├── preprocess.py             # Fase 2: hitung & simpan TV-L1 flow
│   ├── visualize_flow.py         # uji visual flow
│   ├── dataset.py                # Fase 3: PyTorch Dataset + LOSO split
│   ├── train.py                  # Fase 5+6: 1 fold (--test-subject) ATAU LOSO penuh
│   └── models/
│       ├── soa.py                # Single-Orientation Attention (versi rotasi-grid)
│       ├── motion_stream.py      # ResNet-18 pretrained + 4 SOA multi-scale
│       ├── appearance_stream.py  # Swin-Tiny (FPF), in_chans=6
│       ├── facesleuth_r.py       # model utuh: fusion penjumlahan + classifier
│       └── metrics.py            # UF1, UAR, ACC (sklearn macro-average)
└── experiments/run_<timestamp>/  # output tiap run (fold_metrics, predictions, dll)
```

Catatan teknis penting:
- xlsx `Subject=1` → folder `sub01` (zero-pad 2 digit). File frame `reg_img{N}.jpg` TANPA zero-pad.
- Lingkungan: conda env `facesleuth`, Python 3.11, PyTorch CUDA 12.x.
- GPU: RTX 3060 12GB. **Pakai `--num-workers 0`** (di Windows + data kecil, worker
  JUSTRU memperlambat ~7×: 38 menit vs 5.6 menit untuk 3 fold).
- `opencv-contrib-python` (bukan opencv-python) wajib untuk TV-L1.

---

## 4. Arsitektur FaceSleuth-R (yang sudah diimplementasi)

Dua aliran, masing-masing terima input dari onset+apex:

**Motion Stream** (`how it moves`):
- Input: flow 3-channel [B,3,224,224]
- ResNet-18 (pretrained ImageNet) dengan 1 modul SOA disisipkan setelah TIAP tahap
  (layer1→SOA(64), layer2→SOA(128), layer3→SOA(256), layer4→SOA(512)) = 4 SOA multi-scale
- Output: peta [B,512,7,7]

**SOA (Single-Orientation Attention)** — jantung paper:
- theta = parameter yang DIPELAJARI (init 88°, prior vertikal dari paper)
- 3 langkah: (1) Orientation-Aware Pooling via ROTASI grid (-theta, pool, +theta);
  (2) attention vector (Conv1d→GELU→Conv1d→sigmoid); (3) re-weight (kalikan ke input)
- CATATAN: dipilih implementasi "rotasi-grid" (lebih sederhana & stabil), BUKAN
  unfold/fold pseudocode paper (paper tak mendefinisikan unfold_along_theta secara lengkap)

**Appearance Stream** (`where it moves`):
- Input: 6-channel onset+apex [B,6,224,224]
- Swin-Tiny (timm, pretrained, in_chans=6 → timm adaptasi bobot otomatis)
- Output: vektor [B,768]

**Fusion + Classifier**:
- Motion [B,512,7,7] → AdaptiveAvgPool → [B,512] → Linear → fusion_dim(512)
- Appearance [B,768] → Linear → fusion_dim(512)
- **Element-wise ADDITION** (prinsip paper; dilakukan di ruang vektor karena paper
  tak merinci detail dimensi/penjumlahan)
- Classifier: ReLU → Dropout(0.5) → Linear(512, 5)
- Total ~39.5 juta parameter, semua trainable.

### "Celah" paper yang kita isi sendiri (kandidat eksperimen!)
- Bentuk persis input motion stream (kita pilih optical flow TV-L1)
- Jumlah & penempatan SOA (kita pilih 4, satu per tahap)
- Detail fusion (kita pilih pool→project→add di ruang vektor)
- Arsitektur classifier, varian Swin (tiny), jumlah epoch (paper tak sebut)

---

## 5. Konfigurasi training (saat ini)

- Optimizer: **AdamW**, lr **1e-4** (ikut paper)
- Batch: paper pakai 64, TAPI eksperimen kita menunjukkan **32 lebih baik** (lihat hasil)
- Epoch: **30** (konvergensi teramati ~epoch 15-20; loss turun ke ~0.005)
- Weighted CE, bobot dihitung per-fold dari train.
- Seed 42.

Perintah:
```
python src/train.py --test-subject 1 --epochs 20          # uji 1 fold (debug)
python src/train.py --epochs 30 --batch-size 32 --num-workers 0   # LOSO penuh
python src/train.py --subjects 1 2 3 ...                   # subset (uji loop)
```
Output tiap run tersimpan di `experiments/run_<timestamp>/`:
`fold_metrics.csv`, `loss_history.csv`, `predictions.npz`, `summary.json`, `confusion_matrix.png`.

---

## 6. HASIL SEJAUH INI (baseline)

| Run | Batch | Epoch | ACC | UF1 | UAR | Catatan |
|---|---|---|---|---|---|---|
| baseline-1 | 64 | 30 | 0.4797 | 0.4213 | 0.3958 | run pertama |
| **baseline-2** | **32** | **30** | **0.5732** | **0.5489** | **0.5158** | **BASELINE KERJA SAAT INI** |

**Temuan kunci: batch 32 >> batch 64** (UF1 +13 poin). Data kecil → batch kecil &
update "berisik" membantu generalisasi. Layak uji batch 16 berikutnya.

---

## 7. DIAGNOSIS (dari confusion matrix run batch-64; pola serupa di batch-32)

Confusion matrix menunjukkan DUA masalah jelas:

1. **Bias ke kelas "others"** — model kabur ke kelas penampung saat ragu.
   - disgust: 42 dari 63 salah ditebak "others" (cuma 20 benar)
   - repression: 23 dari 27 jadi "others"
   - surprise JUSTRU bagus (15/25 benar) — AU-nya khas (alis+mata naik)
2. **Overfitting berat** — train_loss turun ke ~0.005 (hampir hafal) tapi test ~57%.
   Jurang train-test lebar → augmentasi & regularisasi berpotensi besar.

---

## 8. RENCANA EKSPERIMEN (urut prioritas dampak)

PRINSIP WAJIB: **ubah SATU hal per run**, bandingkan UF1 dengan baseline-2 (0.5489),
catat di tabel hasil. Jangan ubah banyak hal sekaligus (tak bisa tahu mana yang bekerja).

### Tahap 1 — buah menggantung rendah (cepat, kode sudah ada)
- [ ] **E1: batch 16** — lanjutkan tren batch-kecil-lebih-baik
- [ ] **E2: augmentasi** (flip horizontal, rotasi kecil, jitter kecerahan) — lawan overfit.
      CATATAN: hati-hati flip untuk MER karena arah gerak bisa penting; uji empiris.
- [ ] **E3: Focal Loss** (ganti weighted CE) — lawan bias-ke-others secara langsung
- [ ] **E4: regularisasi lebih kuat** (dropout 0.7, weight decay 1e-2) / epoch lebih sedikit

### Tahap 2 — pengungkit BESAR (paling mungkin menuju 80%+)
- [ ] **E5: Transfer learning dari data macro-expression** ala MA2MI.
      Ini yang membawa MA2MI ke 89% (bukan arsitekturnya). Pengungkit terbesar yang
      BELUM dipakai sama sekali. Bisa diterapkan ke arsitektur kita yang ada.

### Tahap 3 — penyempurnaan & evaluasi ulang
- [ ] **E6: hyperparameter tuning** (lr {5e-5, 1e-4, 3e-4}, dll) — TERAKHIR, setelah struktural beres
- [ ] **E7: ensembling** — gabung beberapa model, hampir selalu naikkan skor
- [ ] Kalau setelah Tahap 1-2 masih jauh dari target → pertimbangkan adopsi metode SOTA
      lain (mis. replikasi MA2MI penuh).

---

## 9. CATATAN INTEGRITAS (penting, jangan dilanggar)

Target skor tinggi, TAPI:
- **JANGAN pilih hyperparameter/epoch berdasarkan hasil TEST LOSO** — itu kebocoran
  (test "mengintip" ke keputusan), bikin skor terlalu optimistis & rapuh.
- Sebagian angka tinggi di literatur MER diperoleh dengan praktik bocor semacam ini.
  Kita kejar skor tinggi dengan cara SAH: augmentasi, transfer learning, arsitektur,
  tuning yang benar.
- Kalau menerapkan teknik yang menggelembungkan angka, SEBUTKAN eksplisit di laporan/log
  apa yang dilakukan & konsekuensinya. Skor jujur > skor rapuh.
- Realisme: 90%+ ambisius & tak dijamin. 80%+ jujur sangat berharga & realistis bila
  transfer learning berhasil.

---

## 10. Status & langkah berikutnya

- Pipeline data (Fase 1-3) + model (Fase 4) + training/eval (Fase 5-6): **SELESAI & terverifikasi**.
- Baseline kerja: **batch 32, UF1 0.5489**.
- Langkah berikut yang disarankan: mulai dari **E1 (batch 16)** lalu **E2 (augmentasi)**
  karena overfitting jelas. Lalu lompat ke **E5 (transfer learning)** sebagai pengungkit besar.
- Setiap run baru: catat ke tabel di bagian 6, perbarui diagnosis bila confusion matrix berubah.
