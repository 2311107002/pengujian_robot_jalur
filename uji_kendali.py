"""
PENGUJIAN SISTEM KENDALI ARAH BADAN: P vs PI vs PID vs TANPA (pembanding).

Skenario yang diuji = bagian robot yang memakai sistem kendali: MAJU MENDEKATI target yang terlihat kamera
(daun sebelum diserok, atau mark sebelum membuang). Kodenya sama dengan otak.py:
  error e = sudut target di gambar (derajat, + = kanan), w = PID(e) (°/s), u = w x SPEED_PUTAR / PUTAR_DERAJAT_S,
  kiri = SPEED_DEKATI + u, kanan = SPEED_DEKATI - u.
  TANPA = putar badan sekali sebesar e awal, lalu maju lurus (seperti KENDALI_MODE = "TANPA").

Cara uji:
  1. Letakkan target (daun / mark) di depan robot, misalnya 150 cm, dengan sudut awal tertentu (0°, 15°, 30° ke kanan
     atau kiri; ukur dengan busur / meteran: sudut = atan(geser samping / jarak)).
  2. Jalankan:  python pengujian/uji_kendali.py --mode PID --target mark --sudut-awal 20 --jarak-awal 150 --ulang 1
  3. Robot diam sampai target terlihat 2x berturut-turut, lalu bergerak. Selesai saat target sudah dekat
     (tepi bawah kotak >= --y-dekat x tinggi gambar), target hilang terlalu lama, atau waktu habis.
  4. Setelah berhenti kamu ditanya (bisa dilewati dengan Enter): selisih samping robot ke target (cm),
     dan untuk daun (dengan --keruk) apakah daun masuk sisir.
  Ulangi untuk mode P, PI, PID, TANPA dengan posisi target yang SAMA (minimal 3-5 kali tiap mode).

Ukuran yang dihitung dari error sudut e(t) sejak robot mulai bergerak (t = 0 -> e awal), dibobot waktu:
  RMSE e      = akar rata-rata e²
  tracking error (MAE) = rata-rata |e|
  IAE         = integral |e| dt (derajat·detik), makin kecil makin baik
  e akhir     = rata-rata |e| 3 sampel terakhir
  overshoot   = simpangan terbesar ke sisi berlawanan dengan e awal (derajat)
  waktu tunak = waktu sampai |e| tetap di dalam --toleransi derajat (settling time)
  waktu penyelesaian = waktu dari mulai bergerak sampai target dekat
  sukses      = target dicapai DAN |e akhir| <= --toleransi-sukses (DAN daun masuk sisir / selisih <= --selisih-sukses
                kalau kamu mengisi jawaban)

Hasil:
  pengujian/hasil/kendali/<mode>_<target>_s<sudut>_u<ulang>.csv   deret waktu (t, e, P, I, D, w, u, kiri, kanan, ...)
  pengujian/hasil/ringkasan_kendali.csv                            satu baris per percobaan -> rekap.py
"""
import argparse
import csv
import math
import time

import _umum as U
import config as C


def main():
    ap = argparse.ArgumentParser(description="Uji sistem kendali arah P / PI / PID / TANPA")
    ap.add_argument("--mode", default=C.KENDALI_MODE, help="P / PI / PID / TANPA")
    ap.add_argument("--target", default="mark", choices=["mark", "daun"])
    ap.add_argument("--sudut-awal", type=float, default=0, help="sudut target saat mulai (derajat, + kanan) -> dicatat")
    ap.add_argument("--jarak-awal", type=float, default=0, help="jarak target saat mulai (cm) -> dicatat")
    ap.add_argument("--ulang", type=int, default=1, help="nomor percobaan")
    ap.add_argument("--kecepatan", type=float, default=C.SPEED_DEKATI, help="kecepatan dasar (bawaan SPEED_DEKATI)")
    ap.add_argument("--kp", type=float, default=None, help="ganti Kp (tuning)")
    ap.add_argument("--ki", type=float, default=None, help="ganti Ki")
    ap.add_argument("--kd", type=float, default=None, help="ganti Kd")
    ap.add_argument("--y-dekat", type=float, default=None,
                    help="selesai saat tepi bawah kotak >= ini x tinggi gambar (bawaan: mark MARK_Y_DEKAT, daun 0.90)")
    ap.add_argument("--timeout", type=float, default=25, help="batas waktu bergerak (detik)")
    ap.add_argument("--maks-cm", type=float, default=300, help="pengaman: berhenti setelah menempuh sejauh ini")
    ap.add_argument("--hilang-s", type=float, default=3.0, help="target tidak terlihat selama ini -> GAGAL (hilang)")
    ap.add_argument("--toleransi", type=float, default=5.0, help="pita |e| (derajat) untuk waktu tunak")
    ap.add_argument("--toleransi-sukses", type=float, default=10.0, help="|e akhir| maksimum agar dihitung sukses")
    ap.add_argument("--selisih-sukses", type=float, default=10.0, help="selisih samping maksimum (cm) agar sukses")
    ap.add_argument("--skala-kiri", type=float, default=None,
                    help="GANGGUAN buatan: kalikan motor kiri (mis. 0.85 = kiri 15 %% lebih lemah) -> uji ketahanan")
    ap.add_argument("--skala-kanan", type=float, default=None, help="GANGGUAN buatan untuk motor kanan")
    ap.add_argument("--keruk", action="store_true", help="target daun: setelah dekat, maju menyerok KERUK_S detik")
    ap.add_argument("--coco", action="store_true", help="jalankan COCO juga (seperti robot asli, FPS lebih rendah)")
    ap.add_argument("--tanpa-tanya", action="store_true", help="jangan tanya hasil ukur manual setelah percobaan")
    ap.add_argument("--tunda", type=float, default=5, help="tunggu N detik sebelum mulai")
    ap.add_argument("--stream", type=int, default=0, help="port siaran browser (0 = mati)")
    ap.add_argument("--source", default=None, help="file video (uji program)")
    ap.add_argument("--dummy", action="store_true", help="motor & servo tidak bergerak (uji program)")
    a = ap.parse_args()

    mode = a.mode.upper()
    if a.kp is not None:
        C.KP_BELOK = C.KP_BELOK_P = a.kp
    if a.ki is not None:
        C.KI_BELOK = a.ki
    if a.kd is not None:
        C.KD_BELOK = a.kd
    gangguan = []
    if a.skala_kiri is not None:
        C.MOTOR_SKALA_KIRI *= a.skala_kiri
        gangguan.append(f"kiri x{a.skala_kiri}")
    if a.skala_kanan is not None:
        C.MOTOR_SKALA_KANAN *= a.skala_kanan
        gangguan.append(f"kanan x{a.skala_kanan}")
    gangguan = ", ".join(gangguan) or "tidak ada"
    y_dekat = a.y_dekat if a.y_dekat is not None else (C.MARK_Y_DEKAT if a.target == "mark" else 0.90)

    import gerak as G
    from deteksi_latar import DeteksiLatar, Detektor
    from kamera import Kamera
    from kendali import buat_pengendali, ke_perintah
    from motor import Motor, MotorDummy
    from otak import sudut_x
    from servo import PanTilt

    pid = buat_pengendali(mode)
    dummy = a.dummy or a.source is not None
    servo = PanTilt(dummy=dummy)
    motor = MotorDummy() if dummy else Motor()
    gerak = G.Gerak(motor)
    print("memuat model YOLO ...", flush=True)
    latar = DeteksiLatar(Detektor())
    latar.mode = "dekati" if a.coco else "kunci"
    kamera = Kamera(C.CAMERA_INDEX, C.FRAME_W, C.FRAME_H, C.CAMERA_FPS, a.source)
    stream = None
    if a.stream:
        from stream import MjpegStream
        stream = MjpegStream(a.stream)
    param = (f"Kp {pid.kp} Ki {pid.ki} Kd {pid.kd}" if pid else "putar sekali lalu lurus")
    print(f"Mode {mode} ({param}) | gangguan motor: {gangguan} | target {a.target} | kecepatan dasar {a.kecepatan:.0f} | selesai saat tepi bawah "
          f">= {100 * y_dekat:.0f} % gambar", flush=True)
    U.tunggu_mundur(a.tunda)

    id_uji = (f"{mode}_{a.target}_s{a.sudut_awal:+.0f}_j{a.jarak_awal:.0f}" + ("_ganggu" if gangguan != "tidak ada" else "")
              + f"_u{a.ulang}_{time.strftime('%H%M%S')}")
    path_csv = U.folder_hasil("kendali") / f"{id_uji}.csv"
    f_csv = open(path_csv, "w", newline="")
    log = csv.writer(f_csv)
    log.writerow(["t", "tahap", "e_deg", "p", "i", "d", "w_deg_s", "u_motor", "kiri", "kanan", "y2_rasio", "conf",
                  "latency_ms", "tempuh_cm"])

    sampel, hasil_akhir = [], "?"
    t_gerak = t_lihat = None
    tahap, konfirm, t_lama, e0 = "cari", 0, 0.0, None
    t_cari = time.monotonic()
    pose0 = gerak.pose()

    def tempuh():
        x, y, _ = gerak.pose()
        return math.hypot(x - pose0[0], y - pose0[1])

    try:
        while True:
            frame = kamera.read(lebih_baru_dari=t_lama)
            if frame is None:
                if a.source:
                    hasil_akhir = "video habis"
                    break
                continue
            t_lama = kamera.t
            now = time.monotonic()
            hasil = latar.ambil()
            latar.kirim(frame, t_lama)

            # ---- batas-batas
            if tahap == "cari" and now - t_cari > 15:
                hasil_akhir = "target tidak terlihat di awal"
                break
            if tahap in ("putar", "maju"):
                if now - t_gerak > a.timeout:
                    hasil_akhir = "waktu habis"
                    break
                if tempuh() > a.maks_cm:
                    hasil_akhir = "terlalu jauh (maks-cm)"
                    break
                if tahap == "maju" and now - t_lihat > a.hilang_s:
                    hasil_akhir = "target hilang"
                    break
                if tahap == "maju" and pid and now - t_lihat > C.KENDALI_TARGET_HILANG_S:
                    pid.reset()
                    gerak.kontinu(a.kecepatan, a.kecepatan)         # sama dengan otak.py: maju lurus
            if tahap == "putar" and not gerak.sibuk:
                tahap = "maju"
                t_lihat = now
                gerak.kontinu(a.kecepatan, a.kecepatan)

            if hasil is None:
                continue
            kotak = hasil[a.target]
            segar = hasil["t_frame"] >= (t_gerak or 0)
            if not kotak or not segar:
                if tahap == "cari":
                    konfirm = 0
                continue
            s, x1, y1, x2, y2 = max(kotak, key=lambda k: k[4])          # target paling dekat (paling bawah)
            W, H = hasil["W"], hasil["H"]
            e = sudut_x((x1 + x2) / 2, W, H)
            y2r = y2 / H
            lat = (hasil["t_selesai"] - hasil["t_frame"]) * 1000
            if tahap == "cari":
                konfirm += 1
                if konfirm >= 2:
                    e0 = e
                    t_gerak = t_lihat = time.monotonic()
                    pose0 = gerak.pose()
                    if pid is None:
                        gerak.jalankan(G.putar(e), G.diam(C.PUTAR_JEDA_S))
                        tahap = "putar"
                    else:
                        pid.reset()
                        tahap = "maju"
                        gerak.kontinu(a.kecepatan, a.kecepatan)
                    log.writerow([0.0, "mulai", round(e, 2), "", "", "", "", "", 0, 0, round(y2r, 3), round(s, 3),
                                  round(lat), 0.0])
                    print(f"target terlihat: e awal {e:+.1f}° (tepi bawah {100 * y2r:.0f} %) -> mulai bergerak",
                          flush=True)
                continue
            t = hasil["t_frame"] - t_gerak
            t_lihat = time.monotonic()
            p_ = i_ = d_ = w = u = None
            if tahap == "maju" and pid is not None:
                w = pid.update(e, hasil["t_frame"])
                u = ke_perintah(w)
                gerak.kontinu(a.kecepatan + u, a.kecepatan - u)
                k = pid.terakhir
                p_, i_, d_ = k["p"], k["i"], k["d"]
            kiri, kanan = motor.perintah
            sampel.append(dict(t=t, e=e, tahap=tahap))
            log.writerow([round(t, 3), tahap, round(e, 2), U.bulat(p_), U.bulat(i_), U.bulat(d_), U.bulat(w),
                          U.bulat(u), round(kiri), round(kanan), round(y2r, 3), round(s, 3), round(lat), round(tempuh(), 1)])
            print(f"\r t {t:5.1f} s | {tahap:5s} | e {e:+6.1f}° | u {u if u is not None else 0:+5.1f} | "
                  f"kiri {kiri:4.0f} kanan {kanan:4.0f} | tepi bawah {100 * y2r:3.0f} % | {tempuh():4.0f} cm   ",
                  end="", flush=True)
            if stream and stream.ditonton:
                import cv2
                g = frame.copy()
                cv2.line(g, (W // 2, 0), (W // 2, H), (200, 200, 200), 1)
                cv2.line(g, (0, int(y_dekat * H)), (W, int(y_dekat * H)), (0, 0, 255), 1)
                cv2.rectangle(g, (int(x1), int(y1)), (int(x2), int(y2)), (40, 220, 40), 2)
                stream.update(g)
                stream.status = f"{mode} e {e:+.1f}° | {tahap}"
            if tahap == "maju" and y2r >= y_dekat:
                hasil_akhir = "sampai"
                break
    except KeyboardInterrupt:
        hasil_akhir = "dihentikan"
    finally:
        gerak.stop()
        t_selesai = (time.monotonic() - t_gerak) if t_gerak else float("nan")
        jarak_tempuh = tempuh()

    print()
    keruk_ok = None
    if hasil_akhir == "sampai" and a.target == "daun" and a.keruk:
        print(f"menyerok {C.KERUK_S:.0f} s ...", flush=True)
        gerak.jalankan(G.diam(0.2), G.maju_waktu(C.KERUK_S, "keruk"))
        while gerak.sibuk:
            time.sleep(0.05)
    gerak.close()
    motor.close()
    latar.close()
    servo.close()
    kamera.close()
    f_csv.close()
    if stream:
        stream.close()

    # ------------------------------------------------------------------ ukuran
    # Deret e(t) sejak robot mulai bergerak (t = 0, e = e awal), termasuk saat putar (mode TANPA), supaya semua mode
    # dinilai dari keadaan awal yang sama. RMSE / MAE dibobot waktu (tiap nilai berlaku sampai sampel berikutnya),
    # jadi tidak berat sebelah walaupun jumlah frame per detik berbeda.
    seri = ([(0.0, e0)] if e0 is not None else []) + [(x["t"], x["e"]) for x in sampel if x["t"] > 0]
    es = [e for _, e in seri]
    T = t_selesai if seri and not math.isnan(t_selesai) else (seri[-1][0] if seri else 0.0)
    dts = [(seri[i + 1][0] if i + 1 < len(seri) else max(T, seri[i][0])) - seri[i][0] for i in range(len(seri))]
    tot = sum(dts)
    if tot > 0:
        rmse = math.sqrt(sum(e * e * d for (_, e), d in zip(seri, dts)) / tot)
        iae = sum(abs(e) * d for (_, e), d in zip(seri, dts))
        mae = iae / tot
    else:
        rmse = mae = iae = float("nan")
    tunak = float("nan")
    for idx in range(len(seri)):
        if all(abs(e) <= a.toleransi for _, e in seri[idx:]):
            tunak = seri[idx][0]
            break
    overshoot = 0.0
    if e0 is not None and abs(e0) > a.toleransi:
        sisi = -1 if e0 > 0 else 1
        overshoot = max([sisi * e for e in es] + [0.0])
    e_akhir = U.rata([abs(e) for e in es[-3:]]) if len(es) > 1 else float("nan")

    selisih = None
    if not a.tanpa_tanya and not a.source and not a.dummy:
        try:
            j = input("Selisih samping robot ke target (cm, + = target di kanan robot) [Enter = lewati]: ").strip()
            selisih = float(j) if j else None
            if a.target == "daun" and a.keruk:
                j = input("Daun masuk sisir? (y/n) [Enter = lewati]: ").strip().lower()
                keruk_ok = None if not j else j.startswith("y")
        except (EOFError, ValueError):
            pass
    sukses = hasil_akhir == "sampai" and not (e_akhir > a.toleransi_sukses)
    if selisih is not None:
        sukses = sukses and abs(selisih) <= a.selisih_sukses
    if keruk_ok is not None:
        sukses = sukses and keruk_ok

    baris = {
        "id": id_uji, "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "kp": pid.kp if pid else "",
        "ki": pid.ki if pid else "", "kd": pid.kd if pid else "", "target": a.target, "sudut_awal": a.sudut_awal,
        "jarak_awal_cm": a.jarak_awal, "gangguan": gangguan, "ulang": a.ulang, "kecepatan": a.kecepatan, "hasil": hasil_akhir,
        "e_awal": e0 if e0 is not None else float("nan"), "n_sampel": len(es), "rmse_deg": rmse,
        "mae_deg": mae, "iae_deg_s": iae, "e_maks_deg": max([abs(e) for e in es], default=float("nan")),
        "e_akhir_deg": e_akhir, "overshoot_deg": overshoot, "waktu_tunak_s": tunak, "waktu_selesai_s": t_selesai,
        "tempuh_cm": jarak_tempuh, "selisih_samping_cm": selisih if selisih is not None else float("nan"),
        "daun_masuk": "" if keruk_ok is None else int(keruk_ok), "sukses": int(sukses),
    }
    path_r = U.tambah_ringkasan(U.HASIL / "ringkasan_kendali.csv", baris)
    print("=" * 70)
    print(f"{mode} | {hasil_akhir} | {'SUKSES' if sukses else 'GAGAL'} | e awal {baris['e_awal']:+.1f}° | "
          f"RMSE {rmse:.2f}° | MAE {mae:.2f}° | IAE {iae:.1f}°·s | e akhir {e_akhir:.1f}° | "
          f"overshoot {overshoot:.1f}° | tunak {tunak:.1f} s | selesai {t_selesai:.1f} s | {jarak_tempuh:.0f} cm")
    print(f"Detail: {path_csv}\nRingkasan: {path_r}")


if __name__ == "__main__":
    main()
