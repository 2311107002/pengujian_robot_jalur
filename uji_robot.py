"""
PENGUJIAN ROBOT (kamera + YOLO di kondisi nyata) + KOMPUTASI (FPS, latency, CPU, RAM, suhu).

Satu kali jalan = satu kondisi uji. Robot diam (atau maju pelan kalau --kecepatan > 0), kamera melihat daun yang
kamu letakkan, YOLO berjalan persis seperti saat robot menjelajah (deteksi_latar.py), lalu hasilnya dicatat.

Contoh (jalankan dari folder robot_jalur):
  python pengujian/uji_robot.py --cahaya terang --jarak 50  --jumlah-daun 1
  python pengujian/uji_robot.py --cahaya redup  --jarak 100 --jumlah-daun 1
  python pengujian/uji_robot.py --cahaya terang --jarak 100 --res 640x480
  python pengujian/uji_robot.py --cahaya terang --jarak 100 --gangguan "plastik hijau" --jumlah-daun 1
  python pengujian/uji_robot.py --cahaya terang --jarak 0   --gangguan "rumput saja" --jumlah-daun 0
  python pengujian/uji_robot.py --cahaya terang --jarak 200 --kecepatan 20      # MOTOR BERGERAK maju
  python pengujian/uji_robot.py ... --stream 8080      # lihat di browser http://<ip-pi>:8080
  python pengujian/uji_robot.py ... --simpan-frame 5   # simpan 1 dari 5 frame (untuk dilabeli -> uji_ai.py)

Hasil:
  pengujian/hasil/robot/<id>.csv          satu baris per hasil deteksi (latency, jumlah deteksi, conf, TP/FP/FN, ...)
  pengujian/hasil/ringkasan_robot.csv     satu baris per kali uji (dipakai rekap.py untuk tabel laporan)

Cara hitung TP / FP / FN di lapangan (tanpa melabeli gambar):
  setiap hasil deteksi: TP = min(jumlah deteksi, jumlah daun sebenarnya), FP = deteksi - TP, FN = daun - TP.
  Ini berbasis JUMLAH (tidak mengecek letak kotak). Untuk evaluasi yang ketat, simpan frame (--simpan-frame),
  labeli, lalu jalankan uji_ai.py.
"""
import argparse
import csv
import re
import time

import _umum as U  # noqa: F401  (menambah sys.path)
import cv2

import config as C

WARNA = {"daun": (40, 200, 40), "mark": (0, 0, 255), "Manusia": (255, 0, 200), "Object": (0, 165, 255)}


def nama_aman(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(s)).strip("-") or "x"


def main():
    ap = argparse.ArgumentParser(description="Uji deteksi robot di kondisi nyata + performa komputasi")
    ap.add_argument("--cahaya", default="terang", help="label pencahayaan: terang / redup / ... (bebas)")
    ap.add_argument("--lux", type=float, default=None, help="hasil ukur lux meter (opsional, mis. aplikasi HP)")
    ap.add_argument("--jarak", type=float, default=0, help="jarak SEBENARNYA daun dari lensa kamera (cm), 0 = tidak diisi")
    ap.add_argument("--res", default=f"{C.FRAME_W}x{C.FRAME_H}", help="resolusi kamera, mis. 160x120, 320x240, 640x480")
    ap.add_argument("--gangguan", default="tidak ada", help="gangguan lingkungan, mis. 'rumput', 'plastik hijau', 'bayangan'")
    ap.add_argument("--kecepatan", type=float, default=0, help="perintah motor 0..100 (0 = robot diam). >0 MOTOR BERGERAK")
    ap.add_argument("--maks-cm", type=float, default=None, help="berhenti setelah menempuh sejauh ini (bawaan: jarak - 20)")
    ap.add_argument("--jumlah-daun", type=int, default=1, help="jumlah daun SEBENARNYA yang terlihat kamera (ground truth)")
    ap.add_argument("--target", default="daun", choices=["daun", "mark"], help="kelas yang dihitung")
    ap.add_argument("--mode", default="jelajah", choices=["jelajah", "kunci", "dekati", "aman"],
                    help="mode deteksi_latar: jelajah = model kecil + COCO (seperti robot mencari)")
    ap.add_argument("--durasi", type=float, default=30, help="lama pengukuran (detik) setelah pemanasan")
    ap.add_argument("--pemanasan", type=float, default=3, help="detik awal diabaikan (model & kamera pemanasan)")
    ap.add_argument("--ulang", type=int, default=1, help="nomor pengulangan (1, 2, 3, ...) untuk dicatat")
    ap.add_argument("--catatan", default="", help="catatan bebas")
    ap.add_argument("--tunda", type=float, default=0, help="tunggu N detik sebelum mulai")
    ap.add_argument("--simpan-frame", type=int, default=0, help="simpan 1 dari N hasil deteksi sebagai JPG (0 = tidak)")
    ap.add_argument("--stream", type=int, default=0, help="port siaran browser (0 = mati)")
    ap.add_argument("--source", default=None, help="file video (uji program tanpa kamera)")
    ap.add_argument("--dummy", action="store_true", help="servo dan motor tidak digerakkan")
    a = ap.parse_args()

    w, h = (int(v) for v in a.res.lower().split("x"))
    C.FRAME_W, C.FRAME_H = w, h
    id_uji = "_".join([time.strftime("%Y%m%d_%H%M%S"), nama_aman(a.cahaya), f"{a.jarak:.0f}cm", a.res,
                       nama_aman(a.gangguan), f"v{a.kecepatan:.0f}", f"u{a.ulang}"])
    print(f"ID uji: {id_uji}", flush=True)

    from deteksi_latar import DeteksiLatar, Detektor
    from gerak import Gerak, cm_per_detik
    from kamera import Kamera
    from motor import Motor, MotorDummy
    from otak import jarak_lantai
    from servo import PanTilt

    bergerak = a.kecepatan > 0 and not a.dummy and a.source is None
    servo = PanTilt(dummy=a.dummy or a.source is not None)     # kamera menghadap lurus (posisi default)
    motor = Motor() if bergerak else MotorDummy()
    gerak = Gerak(motor)
    print("memuat model YOLO ...", flush=True)
    latar = DeteksiLatar(Detektor())
    latar.mode = a.mode
    kamera = Kamera(C.CAMERA_INDEX, w, h, C.CAMERA_FPS, a.source)
    monitor = U.MonitorSistem(0.5)
    stream = None
    if a.stream:
        from stream import MjpegStream
        stream = MjpegStream(a.stream)
    maks_cm = a.maks_cm if a.maks_cm is not None else (max(a.jarak - 20, 20) if a.jarak else 100)
    if bergerak:
        print(f"PERHATIAN: motor akan maju dengan perintah {a.kecepatan:.0f} "
              f"(perkiraan {cm_per_detik(a.kecepatan):.1f} cm/s), berhenti setelah {maks_cm:.0f} cm", flush=True)
    U.tunggu_mundur(a.tunda)

    folder_frame = U.folder_hasil("frame", id_uji) if a.simpan_frame else None
    path_csv = U.folder_hasil("robot") / f"{id_uji}.csv"
    f_csv = open(path_csv, "w", newline="")
    log = csv.writer(f_csv)
    log.writerow(["t", "latency_ms", "ms_model", "ms_coco", "n_target", "conf_maks", "cx", "y2_rasio",
                  "jarak_perkiraan_cm", "tp", "fp", "fn", "n_manusia", "n_objek", "terang", "blur", "tempuh_cm"])

    t0 = time.monotonic()
    t_ukur = t0 + a.pemanasan
    t_selesai = t_ukur + a.durasi
    t_lama, n_kamera, n_hasil, n_simpan = 0.0, 0, 0, 0
    info_frame = {}                                      # t_frame -> (terang, blur) frame yang dikirim ke YOLO
    baris, t_deteksi_pertama, tempuh_deteksi_pertama = [], None, None
    sudah_gerak, res_asli = False, a.res
    try:
        while True:
            now = time.monotonic()
            if now >= t_selesai:
                break
            frame = kamera.read(lebih_baru_dari=t_lama)
            if frame is None:
                if a.source:
                    break
                continue
            t_lama = kamera.t
            res_asli = f"{frame.shape[1]}x{frame.shape[0]}"
            if t_lama >= t_ukur:
                n_kamera += 1
            if bergerak and not sudah_gerak and now >= t_ukur:
                gerak.kontinu(a.kecepatan, a.kecepatan)
                sudah_gerak = True
                x0, y0, _ = gerak.pose()
            tempuh = 0.0
            if sudah_gerak:
                x, y, _ = gerak.pose()
                tempuh = ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5
                if tempuh >= maks_cm:
                    gerak.stop()
                    print(f"\nsudah menempuh {tempuh:.0f} cm -> berhenti", flush=True)
                    t_selesai = now

            hasil = latar.ambil()
            if latar.kirim(frame, t_lama):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                info_frame[t_lama] = (float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var()), tempuh)
            if hasil is None:
                continue
            terang, blur, tempuh_f = info_frame.pop(hasil["t_frame"], (None, None, tempuh))
            for k in [k for k in info_frame if k < hasil["t_frame"]]:
                del info_frame[k]
            if hasil["t_frame"] < t_ukur:
                continue
            n_hasil += 1
            kotak = hasil[a.target]
            n = len(kotak)
            tp = min(n, a.jumlah_daun)
            fp, fn = n - tp, a.jumlah_daun - tp
            conf = max((k[0] for k in kotak), default=0.0)
            cx = y2r = jp = None
            if kotak:
                s, x1, y1, x2, y2 = max(kotak, key=lambda k: k[0])
                cx, y2r = (x1 + x2) / 2 / hasil["W"], y2 / hasil["H"]
                jp = jarak_lantai(y2, hasil["H"])
                if t_deteksi_pertama is None:
                    t_deteksi_pertama, tempuh_deteksi_pertama = hasil["t_frame"] - t_ukur, tempuh_f
            ms = hasil["ms"]
            ms_model = ms.get("cari", ms.get("utama"))
            latency = (hasil["t_selesai"] - hasil["t_frame"]) * 1000
            r = [round(hasil["t_frame"] - t_ukur, 3), round(latency, 1), U.bulat(ms_model, 1), U.bulat(ms.get("coco"), 1),
                 n, round(conf, 3), U.bulat(cx, 3), U.bulat(y2r, 3), U.bulat(jp, 1), tp, fp, fn,
                 len(hasil["Manusia"]), len(hasil["Object"]), U.bulat(terang, 1), U.bulat(blur, 1), round(tempuh_f, 1)]
            log.writerow(r)
            baris.append(dict(latency=latency, ms_model=ms_model, ms_coco=ms.get("coco"), n=n, conf=conf if n else None,
                              jp=jp, tp=tp, fp=fp, fn=fn, terang=terang, blur=blur))
            if folder_frame and n_hasil % a.simpan_frame == 0:
                cv2.imwrite(str(folder_frame / f"{id_uji}_{n_hasil:05d}.jpg"), frame)
                n_simpan += 1
            sisa = t_selesai - time.monotonic()
            print(f"\r{n_hasil:4d} hasil | {a.target}: {n} (conf {conf:.2f}) | latency {latency:4.0f} ms | "
                  f"sisa {max(sisa, 0):4.1f} s   ", end="", flush=True)
            if stream and stream.ditonton:
                g = frame.copy()
                for label, warna in WARNA.items():
                    for s, x1, y1, x2, y2 in hasil[label]:
                        cv2.rectangle(g, (int(x1), int(y1)), (int(x2), int(y2)), warna, 2)
                        cv2.putText(g, f"{label} {s:.2f}", (int(x1), max(int(y1) - 3, 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, warna, 1, cv2.LINE_AA)
                stream.update(g)
                stream.status = f"{id_uji} | {a.target} {n} | latency {latency:.0f} ms"
    except KeyboardInterrupt:
        print("\ndihentikan (Ctrl+C): ringkasan tetap disimpan", flush=True)
    finally:
        gerak.stop()
        t_akhir = min(time.monotonic(), t_selesai)
        lama = max(t_akhir - t_ukur, 1e-6)
        gerak.close()
        motor.close()
        latar.close()
        servo.close()
        kamera.close()
        monitor.stop()
        f_csv.close()
        if stream:
            stream.close()
    print()

    # ------------------------------------------------------------------ ringkasan
    TP, FP, FN = (sum(b[k] for b in baris) for k in ("tp", "fp", "fn"))
    P = TP / (TP + FP) if TP + FP else float("nan")
    R = TP / (TP + FN) if TP + FN else float("nan")
    F1 = 2 * P * R / (P + R) if TP else (0.0 if (FP or FN) else float("nan"))
    ada = [b for b in baris if b["n"] > 0]
    jp = [b["jp"] for b in ada if b["jp"] is not None]
    sistem = monitor.ringkas(sejak=t_ukur)
    thr = U.throttled()
    ringkasan = {
        "id": id_uji, "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "cahaya": a.cahaya, "lux": a.lux,
        "jarak_cm": a.jarak, "resolusi": res_asli, "gangguan": a.gangguan, "kecepatan": a.kecepatan,
        "jumlah_daun": a.jumlah_daun, "target": a.target, "mode": a.mode, "ulang": a.ulang, "durasi_s": lama,
        "n_hasil": n_hasil, "fps_kamera": n_kamera / lama, "fps_deteksi": n_hasil / lama,
        "latency_rata_ms": U.rata([b["latency"] for b in baris]),
        "latency_p95_ms": U.persentil([b["latency"] for b in baris], 95),
        "ms_model_rata": U.rata([b["ms_model"] for b in baris]), "ms_coco_rata": U.rata([b["ms_coco"] for b in baris]),
        "tingkat_deteksi_pct": 100 * len(ada) / n_hasil if n_hasil else float("nan"),
        "TP": TP, "FP": FP, "FN": FN, "precision": P, "recall": R, "f1": F1,
        "fp_per_frame": FP / n_hasil if n_hasil else float("nan"),
        "conf_rata": U.rata([b["conf"] for b in ada]),
        "jarak_perkiraan_rata_cm": U.rata(jp),
        "galat_jarak_cm": (U.rata(jp) - a.jarak) if (jp and a.jarak) else float("nan"),
        "deteksi_pertama_s": t_deteksi_pertama if t_deteksi_pertama is not None else float("nan"),
        "jarak_saat_deteksi_pertama_cm": (a.jarak - tempuh_deteksi_pertama)
        if (a.kecepatan > 0 and a.jarak and tempuh_deteksi_pertama is not None) else float("nan"),
        "terang_rata": U.rata([b["terang"] for b in baris]), "blur_rata": U.rata([b["blur"] for b in baris]),
        **sistem, "throttled": thr or "", "frame_disimpan": n_simpan, "catatan": a.catatan,
    }
    path_r = U.tambah_ringkasan(U.HASIL / "ringkasan_robot.csv", ringkasan)
    print("=" * 70)
    if res_asli != a.res:
        print(f"PERHATIAN: kamera memberi {res_asli}, bukan {a.res} (resolusi itu tidak didukung kamera)")
    print(f"Kondisi : cahaya {a.cahaya} | jarak {a.jarak:.0f} cm | {ringkasan['resolusi']} | gangguan {a.gangguan} | "
          f"kecepatan {a.kecepatan:.0f}")
    print(f"AI      : deteksi di {ringkasan['tingkat_deteksi_pct']:.1f} % frame | P {P:.3f} R {R:.3f} F1 {F1:.3f} | "
          f"conf rata {ringkasan['conf_rata']:.2f} | FP/frame {ringkasan['fp_per_frame']:.2f}")
    if jp and a.jarak:
        print(f"Jarak   : perkiraan kamera {U.rata(jp):.0f} cm vs sebenarnya {a.jarak:.0f} cm "
              f"(galat {ringkasan['galat_jarak_cm']:+.0f} cm)")
    print(f"Komputasi: kamera {ringkasan['fps_kamera']:.1f} FPS | deteksi {ringkasan['fps_deteksi']:.2f} FPS | "
          f"latency {ringkasan['latency_rata_ms']:.0f} ms (p95 {ringkasan['latency_p95_ms']:.0f}) | "
          f"CPU {sistem['cpu_rata']:.0f} % (maks {sistem['cpu_maks']:.0f}) | RAM {sistem['ram_rata']:.0f} % | "
          f"suhu maks {sistem['suhu_maks']:.0f} °C | throttled: {U.arti_throttled(thr)}")
    print(f"Detail  : {path_csv}\nRingkasan: {path_r}")


if __name__ == "__main__":
    main()
