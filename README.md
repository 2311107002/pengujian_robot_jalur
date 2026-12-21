# Pengujian Robot Daun Berjalur

Folder ini berisi skrip untuk empat kelompok pengujian. Semua hasil masuk ke `pengujian/hasil/`, lalu `rekap.py`
mengubahnya menjadi tabel dan grafik untuk laporan.

| Kelompok | Skrip | Ukuran |
|---|---|---|
| 1. Robot (kondisi nyata) | `uji_robot.py` | tingkat deteksi, P/R/F1 lapangan, conf, galat perkiraan jarak, jarak deteksi pertama saat bergerak |
| 2. AI (dataset berlabel) | `uji_ai.py` | Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, matriks konfusi, kurva PR |
| 3. Kendali | `uji_kendali.py` (+ `uji_jalur.csv` manual) | RMSE, tracking error (MAE), IAE, overshoot, waktu tunak, success rate, waktu penyelesaian |
| 4. Komputasi | otomatis di `uji_robot.py`, `monitor_sistem.py` | FPS kamera, FPS deteksi, latency, CPU %, RAM %, suhu, throttling |
| Rekap | `rekap.py` | `hasil/rekap/rekap.md`, `tabel_*.csv`, `grafik_*.png` |

## 0. Persiapan

```bash
source ~/robot_env/bin/activate
cd ~/robot_jalur
git pull
sudo systemctl stop robot 2>/dev/null      # program robot tidak boleh jalan bersamaan (kamera & GPIO dipakai)
```

Tidak ada library baru untuk skrip uji. `matplotlib` hanya dibutuhkan `rekap.py` dan grafik `uji_ai.py`. Kalau berat
dipasang di Pi, jalankan dua skrip itu di laptop (lihat bagian 6).

Aturan umum:
- **Ulangi tiap kondisi 3 kali** (`--ulang 1`, `--ulang 2`, `--ulang 3`). Rekap menulis rata-rata ± simpangan baku.
- Ubah **satu variabel** per kelompok uji, sisanya tetap pada nilai acuan: **terang, 100 cm, 320x240, tanpa gangguan, robot diam.**
- Jarak diukur dari **lensa kamera** ke **tengah daun**, di lantai.
- Catat lux kalau ada lux meter (aplikasi HP juga bisa): `--lux 350`. Skrip juga mencatat kecerahan gambar (0–255).

## 1. Pengujian robot

Satu perintah = satu kondisi, 30 detik (ubah dengan `--durasi`). Tambah `--stream 8080` untuk melihat kotak deteksi di
browser, dan `--simpan-frame 5` untuk menyimpan gambar yang nanti bisa dilabeli untuk uji AI per kondisi.

### 1a. Pencahayaan (jarak 100 cm)
```bash
python pengujian/uji_robot.py --cahaya terang --jarak 100 --lux 400 --ulang 1
python pengujian/uji_robot.py --cahaya redup  --jarak 100 --lux 40  --ulang 1
```
Terang = siang / semua lampu menyala. Redup = sore / sebagian lampu dimatikan. Pakai lokasi yang sama.

### 1b. Jarak
```bash
python pengujian/uji_robot.py --jarak 50  --ulang 1
python pengujian/uji_robot.py --jarak 100 --ulang 1
python pengujian/uji_robot.py --jarak 200 --ulang 1
```
> **Perhatikan 50 cm.** Menurut `config.py`, kamera datar setinggi ±18 cm baru melihat lantai mulai ±58 cm di depan
> robot. Daun di 50 cm kemungkinan sebagian atau seluruhnya di luar gambar. Kalau tingkat deteksinya rendah, itu temuan
> yang sah (titik buta kamera), bukan kesalahan model. Tulis di laporan.

Kolom `galat_jarak_cm` membandingkan jarak perkiraan kamera (dari `CAM_TINGGI_CM`) dengan jarak sebenarnya. Angka ini
menguji apakah robot berhenti di tempat yang tepat sebelum menyerok.

### 1c. Resolusi kamera (jarak 100 cm)
```bash
python pengujian/uji_robot.py --res 160x120 --ulang 1
python pengujian/uji_robot.py --res 320x240 --ulang 1
python pengujian/uji_robot.py --res 640x480 --ulang 1
```
Ketiga resolusi ini didukung C270. Input YOLO tetap (model cari 256x192, model utama 320x320), jadi 640x480 diperkecil
dulu (tidak menambah detail, tapi menambah beban decode/resize), sedangkan 160x120 diperbesar (detail hilang).
Dugaan awal: akurasi turun di 160x120, FPS deteksi tidak banyak berubah karena waktu YOLO yang dominan. Data yang membuktikan.

### 1d. Gangguan lingkungan (jarak 100 cm)
`--gangguan` adalah label bebas. Saran gangguan:

| Gangguan | `--jumlah-daun` | Yang diuji |
|---|---|---|
| `"rumput"` (daun di atas rumput) | 1 | latar ramai |
| `"tanah/paving"` | 1 | latar berbeda dari dataset |
| `"plastik hijau"` / `"kertas cokelat"` tanpa daun | **0** | salah deteksi (false positive) |
| `"ranting"` di dekat daun | 1 | benda mirip |
| `"bayangan"` (bayangan orang / pohon jatuh di daun) | 1 | perubahan cahaya lokal |
| `"silau"` (sinar matahari langsung) | 1 | over-exposure |
| `"3 daun"` | **3** | banyak objek |
| `"orang lewat"` | 1 | daun tertutup sebagian |

```bash
python pengujian/uji_robot.py --gangguan "plastik hijau" --jumlah-daun 0 --ulang 1
python pengujian/uji_robot.py --gangguan "3 daun" --jumlah-daun 3 --ulang 1
```
Dengan `--jumlah-daun 0`, setiap deteksi dihitung FP, jadi `FP/frame` langsung menunjukkan seberapa sering robot tertipu.

### 1e. Kecepatan (PWM) — MOTOR BERGERAK
Daun diletakkan 200 cm di depan, robot maju lurus dengan kecepatan tetap. Robot berhenti sendiri setelah menempuh
`jarak - 20` cm (atau `--maks-cm`). Siapkan tangan untuk menangkap robot.
```bash
python pengujian/uji_robot.py --jarak 200 --kecepatan 5  --tunda 5 --ulang 1   # SPEED_JELAJAH
python pengujian/uji_robot.py --jarak 200 --kecepatan 20 --tunda 5 --ulang 1   # SPEED_DEKATI
python pengujian/uji_robot.py --jarak 200 --kecepatan 35 --tunda 5 --ulang 1
python pengujian/uji_robot.py --jarak 200 --kecepatan 50 --tunda 5 --ulang 1   # SPEED_KERUK
```
Lihat `tingkat_deteksi_pct`, `jarak_saat_deteksi_pertama_cm`, dan `blur_rata` (makin kecil makin kabur). Kecepatan
5 (`JELAJAH_CM_S`) belum diukur di `config.py`, jadi ukur dulu dengan `kalibrasi_motor.py` supaya jarak tempuhnya benar.

### Cara hitung P/R/F1 lapangan
Setiap hasil YOLO: TP = min(deteksi, daun sebenarnya), FP = deteksi − TP, FN = daun − TP. Ini berbasis **jumlah**,
tidak mengecek letak kotak. Untuk angka yang ketat per kondisi, simpan frame (`--simpan-frame 5`), labeli, lalu pakai
`uji_ai.py --per-kondisi` (bagian 2).

## 2. Pengujian AI

Pakai bagian **test** dataset Roboflow (export YOLOv8, ada `data.yaml`). Salin ke Pi (atau jalankan di laptop):
```bash
python pengujian/uji_ai.py --model models/daun_mark    --data ~/dataset/data.yaml --split test --visual 20
python pengujian/uji_ai.py --model models/daun_192x256 --data ~/dataset/data.yaml --split test
```
- Yang dinilai adalah **model NCNN yang benar-benar dipakai robot**, bukan `best.pt`. Angkanya bisa sedikit berbeda dari
  `model.val()` di Colab karena export NCNN dan ukuran input. Boleh tulis keduanya di laporan.
- P, R, F1 dihitung pada conf operasional robot (`CONF_DAUN`, `CONF_MARK` = 0.40). Kolom "F1 terbaik" menunjukkan conf
  yang paling seimbang; kalau jauh dari 0.40, pertimbangkan mengubah conf di `config.py`.
- mAP dihitung dengan cara Ultralytics (interpolasi 101 titik). Kelas tanpa label di data uji tidak ikut dirata-rata.
- Hasil: tabel di terminal, `hasil/ringkasan_ai.csv`, grafik PR + F1 + matriks konfusi di `hasil/ai/kurva_<model>.png`,
  dan `--visual N` menyimpan N gambar dengan kotak label (biru) dan prediksi (hijau).

**Per kondisi lapangan:** frame dari `uji_robot.py --simpan-frame` ada di `hasil/frame/<id>/`. Upload ke Roboflow,
labeli, export YOLOv8, lalu:
```bash
python pengujian/uji_ai.py --model models/daun_192x256 --gambar ~/frame_berlabel/images --per-kondisi
```
Nama file dipertahankan, jadi hasil dikelompokkan otomatis per kondisi (cahaya, jarak, resolusi, gangguan, kecepatan).
Akhiran nama dari Roboflow (`_jpg.rf.xxxx`) tidak masalah, tapi bagian depan nama file jangan diubah.

## 3. Pengujian sistem kendali

Yang diuji adalah bagian yang memakai sistem kendali: **robot maju mendekati target sambil mengoreksi arah**.
Error e = sudut target di gambar (derajat). Kodenya sama dengan `otak.py`.

Susunan:
1. Letakkan **mark** 150 cm di depan robot. Untuk sudut awal 15°, geser mark ke samping 150 × tan 15° ≈ **40 cm**.
   Batas pandang kamera ±22°, jadi jangan lebih dari ±20°.
2. Tandai posisi awal robot dengan lakban supaya semua percobaan mulai dari tempat yang sama.
3. Jalankan, lalu jawab pertanyaan di akhir (selisih samping robot ke mark dalam cm; Enter untuk lewati).

```bash
python pengujian/uji_kendali.py --mode TANPA --target mark --sudut-awal 15 --jarak-awal 150 --ulang 1
python pengujian/uji_kendali.py --mode P     --target mark --sudut-awal 15 --jarak-awal 150 --ulang 1
python pengujian/uji_kendali.py --mode PI    --target mark --sudut-awal 15 --jarak-awal 150 --ulang 1
python pengujian/uji_kendali.py --mode PID   --target mark --sudut-awal 15 --jarak-awal 150 --ulang 1
```
Matriks yang disarankan: 4 mode × sudut awal (0°, +15°, −15°) × 3 ulang = **36 percobaan**.

**Uji gangguan** (di sinilah PI/PID biasanya lebih unggul dari P dan TANPA): motor kiri sengaja dilemahkan 15 %,
seolah satu sisi motor lebih lemah atau baterai turun.
```bash
python pengujian/uji_kendali.py --mode PID --sudut-awal 0 --jarak-awal 150 --skala-kiri 0.85 --ulang 1
```
Ulangi untuk keempat mode. Tanpa umpan balik, robot TANPA akan melenceng. P menyisakan error tetap (steady-state),
dan suku I pada PI/PID seharusnya menghapusnya.

**Daun + serok:** `--target daun --keruk` menyerok `KERUK_S` detik setelah daun dekat, lalu bertanya apakah daun masuk
sisir. Jawaban itu ikut menentukan *success rate*.

**Tuning:** `--kp 0.6 --ki 0.2 --kd 0.15` mengganti penguatan tanpa mengubah `config.py`. Nilai yang dipakai ikut tercatat.

Definisi ukuran (e(t) sejak robot mulai bergerak, termasuk e awal, dibobot waktu):

| Ukuran | Rumus / arti |
|---|---|
| RMSE | √( Σ e² Δt / Σ Δt ) |
| Tracking error (MAE) | Σ \|e\| Δt / Σ Δt |
| IAE | Σ \|e\| Δt (derajat·detik) |
| e akhir | rata-rata \|e\| 3 sampel terakhir |
| Overshoot | simpangan terbesar ke sisi berlawanan dari e awal |
| Waktu tunak | waktu sampai \|e\| tetap ≤ 5° (`--toleransi`) |
| Waktu penyelesaian | mulai bergerak → target dekat (tepi bawah kotak ≥ `MARK_Y_DEKAT`) |
| Sukses | target dicapai, \|e akhir\| ≤ 10°, selisih samping ≤ 10 cm (kalau diisi), daun masuk sisir (kalau ditanya) |

### 3b. Uji jalur (manual)
Saat berjalan di jalur, robot tidak punya umpan balik arah (tanpa encoder), jadi galat posisi hanya bisa diukur
dengan meteran. Jalankan `main.py`, tandai dengan lakban posisi tengah robot setiap kali satu jalur selesai, lalu
isi `x_ukur_cm` dan `y_ukur_cm` di **`pengujian/uji_jalur.csv`** (titik (0, 0) = titik awal, y = arah depan saat mulai).
Untuk putaran berikutnya, salin 9 barisnya dan ganti `ulang`. `rekap.py` menghitung RMSE posisi dan galat per titik.

## 4. Komputasi

**Otomatis:** setiap `uji_robot.py` mencatat FPS kamera, FPS deteksi, latency (frame diambil → hasil siap), waktu
model daun dan COCO, CPU, RAM, suhu, dan throttling. Bandingkan antarresolusi (1c) dan antarmode:
```bash
python pengujian/uji_robot.py --mode jelajah   # model kecil + COCO (robot mencari)
python pengujian/uji_robot.py --mode kunci     # model utama saja
python pengujian/uji_robot.py --mode dekati    # model utama + COCO
```

**Program robot penuh:** dua terminal SSH.
```bash
# terminal 1
python main.py --tanpa-motor --log log_komputasi.csv
# terminal 2
python pengujian/monitor_sistem.py --label robot_penuh --durasi 120
```
FPS loop utama ada di `log_komputasi.csv`, dan dibaca oleh `rekap.py --log-robot log_komputasi.csv`.

> **Throttling.** Kalau kolom throttling berisi "tegangan kurang", Pi memperlambat CPU-nya sendiri. Itu terjadi kalau
> buck 5,1 V turun saat motor menarik arus. Angka FPS dari uji itu tidak mewakili, jadi perbaiki catu daya dulu.
> Uji komputasi sebaiknya dijalankan **dengan baterai**, seperti saat robot dipakai.

## 5. Rekap untuk laporan

```bash
python pengujian/rekap.py --log-robot log_komputasi.csv
```
Hasil di `pengujian/hasil/rekap/`: `rekap.md` (semua tabel), `tabel_*.csv` (buka di Excel), `grafik_*.png`.
P/R/F1 gabungan dihitung dari jumlah TP/FP/FN semua pengulangan, bukan rata-rata nilai.

## 6. Memindahkan hasil ke laptop

```bash
# di laptop
scp -r pi@<ip-pi>:~/robot_jalur/pengujian/hasil ./hasil_pi
```
Atau `git add pengujian/hasil && git commit && git push` dari Pi. Di laptop cukup
`pip install numpy opencv-python pyyaml ncnn matplotlib`, taruh folder `hasil` di `pengujian/`, lalu jalankan `rekap.py`.

## File

| File | Isi |
|---|---|
| `_umum.py` | path ke folder robot, pencatat CPU/RAM/suhu (baca `/proc`, tanpa psutil), statistik |
| `uji_robot.py` | uji kondisi nyata + komputasi |
| `uji_ai.py` | P/R/F1/mAP model NCNN pada gambar berlabel YOLO |
| `uji_kendali.py` | P / PI / PID / TANPA saat mendekati target |
| `monitor_sistem.py` | CPU/RAM/suhu saat `main.py` berjalan |
| `uji_jalur.csv` | template ukur posisi manual di akhir tiap jalur |
| `rekap.py` | tabel + grafik dari semua hasil |
