# siber

Watermark tak terlihat dan robust untuk membuktikan kepemilikan foto produk /
karya desain. Watermark disisipkan ke citra sebelum dipublikasikan, lalu dapat
diverifikasi kembali meskipun citra telah dikompresi, di-resize, atau di-crop
ringan.

`siber` menyediakan dua mesin watermark yang dapat dibandingkan:

| Engine | Metode | Payload | Kekuatan utama |
|---|---|---|---|
| `classic` | DWT–DCT–SVD + QIM, Reed–Solomon, sinkronisasi offset/fase | 32-bit + CRC/ECC | Tanpa model, cepat, deterministik |
| `wam` | Watermark Anything Model (Meta, ICLR 2025) via ONNX Runtime | 32-bit | Sangat tahan crop, resize, editing lokal |

Keduanya memakai **kode aset 32-bit** yang dipetakan ke registry SQLite
bertanda tangan Ed25519. Kode saja bukan bukti; bukti kepemilikan berasal dari
record registry (SHA-256, pHash, dimensi, timestamp, tanda tangan).

## Status environment

Proyek ini dikembangkan pada **macOS 12 Intel (x86_64)**. PyTorch modern dan
onnxruntime terbaru tidak menyediakan wheel untuk kombinasi ini, sehingga
engine WAM memakai:

- Python 3.11
- `onnxruntime==1.16.3` (wheel macOS 10.15)
- model ONNX WAM berlisensi MIT dari `neptun-org/wam-onnx`

Pada Linux / macOS Apple Silicon / Windows, gunakan Python 3.10+ dan
`onnxruntime>=1.20` seperti biasa. Model WAM diunduh terpisah (± 378 MB) dengan
verifikasi SHA-256.

## Instalasi

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,wam]"
```

Di mesin pengembangan ini sudah tersedia interpreter mandiri dan venv:

```bash
.python311/bin/python3.11 -V     # 3.11.18
.venv311/bin/siber --version
```

Inisialisasi proyek (registry, kunci, direktori model):

```bash
.venv311/bin/siber init
```

Unduh model WAM (sekali saja):

```bash
.venv311/bin/siber models install
.venv311/bin/siber doctor
```

Model dapat juga diunduh manual ke `.siber/models/`:

- `wam-mit-embedder.onnx` — SHA-256 `dd5bd74f…a61eb5`
- `wam-mit-detector.onnx` — SHA-256 `022cd9d3…927cf0`

## Web UI lokal

Kalau tidak mau mengetik perintah, jalankan UI di browser:

```bash
pip install -e ".[web]"        # fastapi, uvicorn, jinja2, python-multipart
siber web                      # http://127.0.0.1:8765
siber web --port 9000          # port lain
```

Halaman berisi: inisialisasi proyek, tambah pemilik, daftar aset, embed
(pilih engine/kekuatan/kualitas), ekstrak kode, dan verifikasi kepemilikan.
Hasil embed bisa diunduh langsung dari halaman. Semua data tetap di folder
`.siber/` proyek; server hanya bind ke `127.0.0.1` dan tidak punya autentikasi,
jadi jangan di-bind ke `0.0.0.0` di jaringan terbuka.

## Alur cepat

```bash
# 1. Daftarkan pemilik dan aset asli
siber owner add "Nama Brand" --contact "halo@brand.id"
siber asset add foto.jpg --owner "Nama Brand"

# 2. Sisipkan watermark (pilih engine)
siber embed foto.jpg --asset <id-aset> --engine classic -o foto_wm.jpg
siber embed foto.jpg --asset <id-aset> --engine wam -o foto_wm_wam.jpg

# 3. Verifikasi salinan yang ditemukan di internet
siber verify salinan.jpg --report bukti.html

# 4. Benchmark kedua engine
siber bench --quick
```

`asset add` menampilkan ID aset dan kode 32-bit. ID boleh dipanggil dengan
prefix (mis. 8 karakter pertama).

## Perintah

| Perintah | Fungsi |
|---|---|
| `siber init` | Buat registry SQLite, kunci Ed25519, kunci watermark |
| `siber doctor` | Cek dependensi, model, dan registry |
| `siber owner add/list` | Kelola pemilik |
| `siber asset add/list` | Daftarkan aset, alokasikan kode 32-bit |
| `siber embed ...` | Sisipkan watermark (`classic`, `wam`, atau `both`) |
| `siber extract ...` | Baca watermark tanpa registry |
| `siber verify ...` | Verifikasi terhadap registry + fallback visual |
| `siber bench` | Benchmark robustness & imperceptibility |
| `siber web` | Web UI lokal (butuh extra `web`) |
| `siber models install/status` | Unduh/cek model WAM |

Opsi penting:

```bash
siber embed foto.jpg --asset <id> --engine both       # dua file output
siber embed foto.jpg --asset <id> --strength high     # low|medium|high|angka
siber verify salinan.jpg --engines wam --max-hamming 3
siber verify salinan.jpg --fast                       # lewati ORB
siber bench --images samples/ --out bench-out         # foto asli lebih baik
```

Kode keluar `verify`:

- `0` — watermark cocok / kemungkinan cocok
- `2` — tidak ada kecocokan
- `3` — hanya kemiripan visual (watermark tidak terbaca)

## Cara kerja

### Classic (DWT–DCT–SVD)

1. Luminance dihitung langsung dari RGB (tanpa round-trip YCbCr yang lossy).
2. DWT Haar level 1–2; subband LL dibagi blok 8×8.
3. Setiap blok di-DCT, lalu SVD. Nilai singular terbesar **S0** dimodulasi
   dengan QIM: bit 0 → kelipatan genap, bit 1 → kelipatan ganjil dari `step`.
4. Payload 96 bit = kode 32-bit + CRC16 + Reed–Solomon 6 byte ECC.
5. Pemetaan bit `(kolom + baris × stride) % 96` membuat crop hanya
   menyebabkan rotasi payload. Ekstraksi mencoba offset blok 0, 2, 4, 6 pada
   subband LL (setara 0–24 px pada citra asli untuk level 2) dan semua fase
   rotasi; RS + CRC memilih hasil yang benar.
6. Resize ditangani dengan mencoba dimensi asli dari registry sebagai kandidat
   skala. Untuk verifikasi mandiri, `extract` mencoba beberapa skala terbatas.
7. Perubahan kecerahan global (mis. +10%) menggeser S0 dan memutus paritas QIM.
   Sebelum pencarian flip, ekstraksi mengestimasi gain efektif dari konsentrasi
   S0 pada lattice QIM lalu mencoba ulang decoding pada beberapa kandidat gain.

Default `step`: low 64, medium 100, high 150. Pada foto uji, medium memberi
PSNR ≈ 42–43 dB dan SSIM ≈ 0.996.

### WAM (ONNX)

1. Citra di-resize ke 256×256, dinormalisasi dengan mean/std ImageNet
   (bukan [-1, 1]) sesuai pipeline latih resmi.
2. Embedder menghasilkan delta; delta di-upscale bilinear ke resolusi asli,
   dikalikan `scaling_w`, lalu diredam dengan JND `jnd_1_3_blue` resmi agar
   perubahan tidak terlihat.
3. Detector mengembalikan mask lokal + 32 logit bit. Area dengan mask > 0,5
   dirata-ratakan untuk memutuskan bit; skor deteksi = rata-rata mask.
4. Detector selalu me-resize input ke 256×256, sehingga crop/resize menggeser
   fase resampling. Ekstraksi menjalankan 16 variasi padding refleksi (0–30 px)
   dan melakukan majority vote atas 3 varian paling yakin. Ini menekan error
   bit pada serangan gabungan tanpa mengubah citra.
5. Registry mencocokkan kode dengan toleransi Hamming (default ≤ 3 bit).

Kualitas default (`medium`, `scaling_w` 0,35) pada foto uji: PSNR ≈ 42 dB,
SSIM ≈ 0,99. Preset `low` 0,25 dan `high` 0,50 tersedia lewat `--strength`.
WAM menangani crop/resize secara native; biaya utamanya adalah model 378 MB
dan inferensi CPU (detector 96M parameter, beberapa detik per verifikasi
karena TTA).

## Registry dan bukti

Tabel `owners`, `assets`, `embeds` disimpan di `.siber/registry.db`.
Setiap aset ditandatangani Ed25519 atas:

```
asset_id | owner_id | code | sha256 | phash | width x height | created_at
```

`siber verify` memeriksa tanda tangan dan menampilkan statusnya. Jika watermark
tidak terbaca, pipeline fallback:

1. kecocokan pHash terhadap aset terdaftar;
2. ekstraksi ulang classic setelah resize ke dimensi asli;
3. ORB keypoint matching (RANSAC similarity) sebagai bukti pendukung visual.

**Penting:** laporan ini adalah alat bantu bukti, bukan jaminan hukum. Watermark
melindungi dari penggunaan ulang kasual, bukan dari penyerang yang sengaja
menghapus watermark dengan model publik.

## Benchmark

```bash
siber bench --quick                 # 4 gambar sintetis, 5 serangan
siber bench                         # suite lengkap
siber bench --images samples/       # gunakan foto produk asli
```

Hasil ditulis ke `bench-out/report.html`, `bench-out/results.csv`, dan
`bench-out/config.json`. Serangan mencakup JPEG q90–q30, resize 0.5×–1.5×,
crop 5–20% (termasuk crop offset), brightness/contrast, blur, noise, dan
pipeline screenshot. Kolom **Pulih** berarti kode 32-bit kembali tepat
(Hamming 0); kolom **Cocok ≤3** berarti payload valid dan Hamming ≤3, yaitu
toleransi yang dipakai `siber verify` untuk WAM. Engine `wam` memakai TTA 16
padding sehingga benchmark lebih lama daripada `classic`; batasi dengan
`--engines classic` atau `--engines wam` bila hanya ingin membandingkan satu
engine.

## Keterbatasan

- Engine `classic` kuat untuk JPEG, crop ringan, dan resize terpisah, tetapi
  kombinasi resize + crop + JPEG sekaligus dapat melewati batas sinkronisasi
  bloknya. Untuk skenario marketplace yang menyerang ketiganya sekaligus,
  gunakan `--engine wam`.
- WAM adalah model publik; kode 32-bit bisa dibaca siapa pun yang punya model.
  Kekuatan bukti ada pada registry bertimestamp dan bertanda tangan.
- Registry lokal harus dijaga; hilangnya database berarti kehilangan catatan
  kepemilikan.
- Jangan gunakan alat ini untuk mengklaim karya milik orang lain.

## Lisensi

Kode `siber` MIT. Model WAM SA-1B dan ONNX export berlisensi MIT; lihat
`facebookresearch/watermark-anything` dan `neptun-org/wam-onnx`.
