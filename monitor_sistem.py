"""
PEMANTAU KOMPUTASI saat PROGRAM ROBOT LENGKAP berjalan (main.py), dijalankan di terminal SSH KEDUA.

  Terminal 1:  python main.py --tanpa-motor          (atau jalan sungguhan)
  Terminal 2:  python pengujian/monitor_sistem.py --label robot_penuh --durasi 120

Dicatat tiap --interval detik: CPU seluruh Pi (%), CPU proses main.py (% dari 1 core, maks 400 di Pi 3),
RAM terpakai (%), memori proses main.py (MB), suhu CPU (°C). Di akhir: status throttling (tegangan kurang / panas).
FPS dan latency YOLO program robot diambil dari log_robot.csv (kolom fps) -> lihat rekap.py --log-robot.

Hasil: pengujian/hasil/sistem/<label>_<jam>.csv  dan satu baris di pengujian/hasil/ringkasan_sistem.csv
"""
import argparse
import csv
import time

import _umum as U


def main():
    ap = argparse.ArgumentParser(description="Catat CPU / RAM / suhu Pi saat program robot berjalan")
    ap.add_argument("--label", default="main", help="nama pengujian, mis. robot_penuh, tanpa_coco, res640")
    ap.add_argument("--proses", default="main.py", help="kata di baris perintah proses yang dipantau")
    ap.add_argument("--durasi", type=float, default=60, help="lama pencatatan (detik)")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()

    pid = U.cari_pid(a.proses)
    if pid is None:
        print(f"PERINGATAN: proses '{a.proses}' tidak ditemukan -> hanya CPU/RAM seluruh Pi yang dicatat")
    else:
        print(f"memantau PID {pid} ({a.proses})")
    mon = U.MonitorSistem(a.interval, pid=pid)
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < a.durasi:
            time.sleep(a.interval)
            if mon.sampel:
                s = mon.sampel[-1]
                cp = "-" if s["cpu_proses"] is None else f"{s['cpu_proses']:.0f}"
                print(f"\r{time.monotonic() - t0:5.0f} s | CPU Pi {s['cpu']:5.1f} % | CPU {a.proses} {cp:>4s} % | "
                      f"RAM {s['ram']:4.1f} % ({s['ram_mb']:.0f} MB) | suhu {s['suhu'] or 0:4.1f} °C   ",
                      end="", flush=True)
    except KeyboardInterrupt:
        pass
    mon.stop()
    print()
    path = U.folder_hasil("sistem") / f"{a.label}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "cpu_pi", "cpu_proses", "ram_pct", "ram_mb", "rss_mb", "suhu"])
        for s in mon.sampel:
            w.writerow([round(s["t"] - t0, 2), round(s["cpu"], 1), U.bulat(s["cpu_proses"], 1), round(s["ram"], 1),
                        round(s["ram_mb"]), U.bulat(s["rss_mb"], 1), U.bulat(s["suhu"], 1)])
    r = mon.ringkas()
    thr = U.throttled()
    U.tambah_ringkasan(U.HASIL / "ringkasan_sistem.csv", {
        "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "label": a.label, "durasi_s": time.monotonic() - t0, **r,
        "throttled": thr or "", "arti_throttled": U.arti_throttled(thr)})
    print(f"CPU Pi rata {r['cpu_rata']:.0f} % (maks {r['cpu_maks']:.0f}) | CPU proses {r['cpu_proses_rata']:.0f} % | "
          f"RAM {r['ram_rata']:.0f} % (maks {r['ram_maks']:.0f}) | memori proses {r['rss_mb_rata']:.0f} MB | "
          f"suhu maks {r['suhu_maks']:.0f} °C | throttled: {U.arti_throttled(thr)}")
    print(f"Detail: {path}")


if __name__ == "__main__":
    main()
