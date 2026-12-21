"""
REKAP SEMUA HASIL UJI -> tabel + grafik untuk laporan.

  python pengujian/rekap.py                          # baca semua ringkasan_*.csv di pengujian/hasil/
  python pengujian/rekap.py --log-robot log_robot.csv   # tambah statistik FPS program robot penuh (main.py)

Hasil di pengujian/hasil/rekap/:
  rekap.md              semua tabel (markdown, bisa ditempel ke laporan / dibuka di VS Code)
  tabel_*.csv           tabel yang sama (buka di Excel / Google Sheets)
  grafik_*.png          grafik (butuh matplotlib; paling mudah jalankan rekap.py di laptop)

Precision / Recall / F1 gabungan dihitung dari JUMLAH TP, FP, FN semua pengulangan (bukan rata-rata nilai),
supaya pengulangan dengan frame lebih banyak berbobot sesuai jumlah frame-nya.
"""
import argparse
import csv
import glob
import math
from collections import OrderedDict, defaultdict
from pathlib import Path

import _umum as U

OUT = None


def baca(nama):
    rows = []
    for p in sorted(U.HASIL.glob(nama.replace(".csv", "*.csv"))):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def angka(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def kelompok(rows, kunci):
    g = OrderedDict()
    for r in rows:
        for k in kunci:
            r.setdefault(k, "")                      # baris dari versi skrip lama yang belum punya kolom ini
    for r in sorted(rows, key=lambda r: tuple((angka(r[k]) is None, angka(r[k]) or 0, r[k]) for k in kunci)):
        g.setdefault(tuple(r[k] for k in kunci), []).append(r)
    return g


def m(rows, k):
    return U.rata([angka(r.get(k)) for r in rows])


def msd(rows, k, n=2):
    x = [angka(r.get(k)) for r in rows]
    x = [v for v in x if v is not None]
    if not x:
        return "-"
    return f"{U.rata(x):.{n}f}" + (f" ± {U.simpangan(x):.{n}f}" if len(x) > 1 else "")


def prf(rows):
    tp, fp, fn = (sum(angka(r[k]) or 0 for r in rows) for k in ("TP", "FP", "FN"))
    P = tp / (tp + fp) if tp + fp else float("nan")
    R = tp / (tp + fn) if tp + fn else float("nan")
    F = 2 * P * R / (P + R) if tp else (0.0 if fp or fn else float("nan"))
    return P, R, F


def f(v, n=2):
    if isinstance(v, str):
        return v
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{n}f}"


class Laporan:
    def __init__(self):
        self.md = ["# Rekap Pengujian Robot Daun Berjalur\n"]

    def judul(self, t, ket=""):
        self.md.append(f"\n## {t}\n")
        if ket:
            self.md.append(ket + "\n")

    def tabel(self, nama, header, isi, ket=""):
        if not isi:
            return
        if ket:
            self.md.append(f"**{ket}**\n")
        self.md.append("| " + " | ".join(header) + " |")
        self.md.append("|" + "|".join("---" for _ in header) + "|")
        for r in isi:
            self.md.append("| " + " | ".join(str(x) for x in r) + " |")
        self.md.append("")
        with open(OUT / f"tabel_{nama}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(isi)

    def simpan(self):
        (OUT / "rekap.md").write_text("\n".join(self.md))


def plt_():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


# ------------------------------------------------------------------------------------------------ robot
VARIABEL = [("cahaya", "Pencahayaan"), ("jarak_cm", "Jarak (cm)"), ("resolusi", "Resolusi"),
            ("gangguan", "Gangguan lingkungan"), ("kecepatan", "Kecepatan (PWM)")]


def rekap_robot(L, rows):
    if not rows:
        return
    L.judul("1. Pengujian robot (kondisi nyata)",
            "TP/FP/FN dihitung per hasil deteksi dari jumlah daun sebenarnya. Tingkat deteksi = % frame dengan "
            "minimal satu daun terdeteksi.")
    kunci = ["cahaya", "jarak_cm", "resolusi", "gangguan", "kecepatan", "jumlah_daun"]
    isi = []
    for k, g in kelompok(rows, kunci).items():
        P, R, F = prf(g)
        isi.append([*k, len(g), msd(g, "tingkat_deteksi_pct", 1), f(P, 3), f(R, 3), f(F, 3), msd(g, "conf_rata"),
                    f(m(g, "fp_per_frame")), f(m(g, "galat_jarak_cm"), 0), f(m(g, "jarak_saat_deteksi_pertama_cm"), 0),
                    f(m(g, "terang_rata"), 0), f(m(g, "blur_rata"), 0)])
    L.tabel("robot_semua", ["Cahaya", "Jarak (cm)", "Resolusi", "Gangguan", "Kecepatan", "Daun", "n uji",
                            "Tingkat deteksi (%)", "Precision", "Recall", "F1", "Conf", "FP/frame",
                            "Galat jarak (cm)", "Jarak deteksi pertama (cm)", "Kecerahan", "Ketajaman (blur)"], isi,
            "Tabel 1a. Semua kondisi")
    plt = plt_()
    for i, (var, nama) in enumerate(VARIABEL):
        g = kelompok(rows, [var])
        if len(g) < 2:
            continue
        isi = []
        for k, gg in g.items():
            P, R, F = prf(gg)
            isi.append([k[0], len(gg), f(m(gg, "tingkat_deteksi_pct"), 1), f(P, 3), f(R, 3), f(F, 3),
                        f(m(gg, "conf_rata")), f(m(gg, "fps_deteksi")), f(m(gg, "latency_rata_ms"), 0)])
        L.tabel(f"robot_{var}", [nama, "n uji", "Tingkat deteksi (%)", "Precision", "Recall", "F1", "Conf",
                                 "FPS deteksi", "Latency (ms)"], isi,
                f"Tabel 1{'bcdef'[i]}. Pengaruh {nama.lower()} (rata-rata semua uji dengan nilai itu)")
        if plt:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            xs = [str(r[0]) for r in isi]
            for j, (lab, col) in enumerate([("Precision", 3), ("Recall", 4), ("F1", 5)]):
                ys = [angka(r[col]) or 0 for r in isi]
                ax.bar([x + (j - 1) * 0.27 for x in range(len(xs))], ys, 0.27, label=lab)
            ax.set_xticks(range(len(xs)), xs)
            ax.set(ylim=(0, 1.05), xlabel=nama, ylabel="nilai", title=f"Deteksi daun vs {nama.lower()}")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT / f"grafik_robot_{var}.png", dpi=130)
            plt.close(fig)


def rekap_komputasi(L, rows, sistem, log_robot):
    if not rows and not sistem and not log_robot:
        return
    L.judul("2. Komputasi (Raspberry Pi 3B+ dan kamera)",
            "FPS kamera = frame yang dibaca per detik; FPS deteksi = hasil YOLO per detik; latency = dari frame "
            "diambil kamera sampai hasil deteksi siap. CPU 100 % = keempat core penuh.")
    if rows:
        isi = []
        for k, g in kelompok(rows, ["resolusi", "mode"]).items():
            isi.append([*k, len(g), msd(g, "fps_kamera", 1), msd(g, "fps_deteksi", 2), msd(g, "latency_rata_ms", 0),
                        f(m(g, "latency_p95_ms"), 0), f(m(g, "ms_model_rata"), 0), f(m(g, "ms_coco_rata"), 0),
                        msd(g, "cpu_rata", 0), f(m(g, "cpu_maks"), 0), msd(g, "ram_rata", 1),
                        f(m(g, "rss_mb_rata"), 0), f(max([v for r in g if (v := angka(r["suhu_maks"])) is not None], default=None), 1),
                        ", ".join(sorted({r["throttled"] for r in g if r["throttled"]})) or "-"])
        L.tabel("komputasi", ["Resolusi", "Mode deteksi", "n uji", "FPS kamera", "FPS deteksi", "Latency (ms)",
                              "Latency p95 (ms)", "Model daun (ms)", "COCO (ms)", "CPU (%)", "CPU maks (%)",
                              "RAM (%)", "Memori proses (MB)", "Suhu maks (°C)", "Throttled"], isi,
                "Tabel 2a. Performa per resolusi (dari uji_robot.py)")
        plt = plt_()
        if plt and len(isi) > 1:
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
            xs = [f"{r[0]}\n{r[1]}" for r in isi]
            ax[0].bar(xs, [angka(r[4].split(" ")[0]) or 0 for r in isi], color="#4c78a8")
            ax[0].set(ylabel="FPS deteksi", title="FPS deteksi")
            ax[1].bar(xs, [angka(r[5].split(" ")[0]) or 0 for r in isi], color="#f58518")
            ax[1].set(ylabel="ms", title="Latency")
            for x in ax:
                x.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT / "grafik_komputasi.png", dpi=130)
            plt.close(fig)
    if sistem:
        isi = [[r["label"], f(angka(r["durasi_s"]), 0), f(angka(r["cpu_rata"]), 0), f(angka(r["cpu_maks"]), 0),
                f(angka(r["cpu_proses_rata"]), 0), f(angka(r["ram_rata"]), 1), f(angka(r["rss_mb_rata"]), 0),
                f(angka(r["suhu_maks"]), 1), r["arti_throttled"]] for r in sistem]
        L.tabel("sistem", ["Label", "Durasi (s)", "CPU Pi (%)", "CPU maks (%)", "CPU main.py (% 1 core)", "RAM (%)",
                           "Memori main.py (MB)", "Suhu maks (°C)", "Throttling"], isi,
                "Tabel 2b. Program robot penuh (monitor_sistem.py)")
    if log_robot:
        isi = []
        for p in log_robot:
            with open(p, newline="") as fh:
                rr = list(csv.DictReader(fh))
            per_state = defaultdict(list)
            for r in rr:
                v = angka(r.get("fps"))
                if v:
                    per_state[r["state"]].append(v)
                    per_state["(semua)"].append(v)
            for st, v in sorted(per_state.items()):
                isi.append([Path(p).name, st, len(v), f(U.rata(v), 1), f(U.persentil(v, 50), 1), f(min(v), 1),
                            f(max(v), 1)])
        L.tabel("fps_robot", ["Log", "State", "Frame", "FPS rata", "FPS median", "FPS min", "FPS maks"], isi,
                "Tabel 2c. FPS loop utama program robot (log_robot.csv)")


def rekap_ai(L, rows):
    if not rows:
        return
    L.judul("3. Pengujian AI (dataset berlabel)",
            "P, R, F1 pada conf operasional robot (config.py), mAP dengan interpolasi 101 titik (cara Ultralytics). "
            "Hanya hasil terbaru untuk tiap model / data / kelompok / kelas.")
    akhir = OrderedDict()
    for r in rows:
        akhir[(r["model"], r["data"], r["split"], r["kelompok"], r["kelas"])] = r
    isi = [[r["model"], Path(r["data"]).name, r["split"], r["kelompok"], r["kelas"], r["n_gambar"], r["n_label"],
            r["conf"], f(angka(r["precision"]), 3), f(angka(r["recall"]), 3), f(angka(r["f1"]), 3),
            f(angka(r["mAP50"]), 3), f(angka(r["mAP50_95"]), 3), f(angka(r["f1_terbaik"]), 3),
            f(angka(r["conf_f1_terbaik"]), 2), f(angka(r["ms_per_gambar"]), 0)] for r in akhir.values()]
    L.tabel("ai", ["Model", "Data", "Split", "Kelompok", "Kelas", "Gambar", "Label", "Conf", "Precision", "Recall",
                   "F1", "mAP@0.5", "mAP@0.5:0.95", "F1 terbaik", "Conf F1 terbaik", "ms/gambar"], isi, "Tabel 3.")


def rekap_kendali(L, rows):
    if not rows:
        return
    L.judul("4. Pengujian sistem kendali arah (P / PI / PID / TANPA)",
            "e = sudut target di gambar kamera. RMSE, MAE (tracking error), dan IAE dihitung sejak robot mulai bergerak "
            "(termasuk e awal dan putar badan pada mode TANPA), dibobot waktu. "
            "Nilai ditulis rata-rata ± simpangan baku. Success rate = % percobaan sukses.")
    urut = {"TANPA": 0, "P": 1, "PI": 2, "PID": 3}
    for kunci, nama, ket in [(["mode"], "kendali", "Tabel 4a. Per mode (semua posisi awal)"),
                             (["mode", "target", "sudut_awal"], "kendali_sudut", "Tabel 4b. Per mode dan sudut awal"),
                             (["mode", "gangguan"], "kendali_gangguan", "Tabel 4c. Per mode dan gangguan motor")]:
        g = kelompok(rows, kunci)
        g = OrderedDict(sorted(g.items(), key=lambda kv: (urut.get(kv[0][0], 9),) + kv[0][1:]))
        isi = []
        for k, gg in g.items():
            n_ok = sum(int(angka(r["sukses"]) or 0) for r in gg)
            isi.append([*k, len(gg), f"{100 * n_ok / len(gg):.0f} % ({n_ok}/{len(gg)})", msd(gg, "rmse_deg"),
                        msd(gg, "mae_deg"), msd(gg, "iae_deg_s", 1), msd(gg, "e_akhir_deg"), msd(gg, "overshoot_deg"),
                        msd(gg, "waktu_tunak_s"), msd(gg, "waktu_selesai_s"), msd(gg, "selisih_samping_cm", 1)])
        L.tabel(nama, [*(c.replace("_", " ").title() for c in kunci), "n", "Success rate", "RMSE (°)",
                       "Tracking error MAE (°)", "IAE (°·s)", "e akhir (°)", "Overshoot (°)", "Waktu tunak (s)",
                       "Waktu penyelesaian (s)", "Selisih samping (cm)"], isi, ket)
    plt = plt_()
    if not plt:
        return
    warna = {"TANPA": "#888888", "P": "#4c78a8", "PI": "#f58518", "PID": "#54a24b"}
    files = sorted(glob.glob(str(U.HASIL / "kendali" / "*.csv")))
    if files:
        fig, ax = plt.subplots(figsize=(8, 4))
        sudah = set()
        for p in files:
            mode = Path(p).name.split("_")[0]
            with open(p, newline="") as fh:
                rr = [r for r in csv.DictReader(fh) if r["tahap"] in ("mulai", "putar", "maju")]
            if not rr:
                continue
            ax.plot([float(r["t"]) for r in rr], [float(r["e_deg"]) for r in rr], color=warna.get(mode, "k"),
                    alpha=0.7, lw=1.2, label=None if mode in sudah else mode)
            sudah.add(mode)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="waktu (s)", ylabel="error sudut e (°)", title="Respon error arah saat mendekati target (t = 0: mulai bergerak)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "grafik_kendali_error.png", dpi=130)
        plt.close(fig)
    g = kelompok(rows, ["mode"])
    g = OrderedDict(sorted(g.items(), key=lambda kv: urut.get(kv[0][0], 9)))
    modes = [k[0] for k in g]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for x, (kol, judul) in zip(ax, [("rmse_deg", "RMSE (°)"), ("waktu_selesai_s", "Waktu penyelesaian (s)"),
                                   ("sukses", "Success rate (%)")]):
        ys = [m(gg, kol) * (100 if kol == "sukses" else 1) for gg in g.values()]
        sd = [0 if kol == "sukses" else U.simpangan([angka(r[kol]) for r in gg]) for gg in g.values()]
        x.bar(modes, [0 if math.isnan(y) else y for y in ys], yerr=[0 if math.isnan(s) else s for s in sd],
              color=[warna.get(mo, "k") for mo in modes], capsize=4)
        x.set_title(judul)
        x.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "grafik_kendali_banding.png", dpi=130)
    plt.close(fig)


def rekap_jalur(L):
    """uji_jalur.csv (diisi manual): posisi robot sebenarnya di akhir tiap jalur vs titik rencana."""
    p = U.HERE / "uji_jalur.csv"
    if not p.exists():
        return
    with open(p, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if angka(r.get("x_ukur_cm")) is not None and angka(r.get("y_ukur_cm")) is not None]
    if not rows:
        return
    for r in rows:
        r["galat"] = math.hypot(angka(r["x_ukur_cm"]) - angka(r["x_rencana_cm"]),
                                angka(r["y_ukur_cm"]) - angka(r["y_rencana_cm"]))
    L.judul("5. Pengujian jalur (posisi diukur manual)",
            "Galat = jarak titik tengah robot ke titik rencana di akhir tiap jalur. RMSE posisi = akar rata-rata galat². "
            "Robot tanpa encoder, jadi galat biasanya bertambah dari jalur ke jalur.")
    isi = []
    for k, g in kelompok(rows, ["kendali", "ulang"]).items():
        e = [r["galat"] for r in g]
        isi.append([*k, len(g), f(U.rmse(e), 1), f(U.rata(e), 1), f(max(e), 1), f(e[-1], 1)])
    L.tabel("jalur", ["Kendali", "Ulang", "Titik", "RMSE posisi (cm)", "Galat rata (cm)", "Galat maks (cm)",
                      "Galat titik terakhir (cm)"], isi, "Tabel 5a. Per putaran")
    isi = [[k[0], len(g), f(U.rata([r["galat"] for r in g]), 1), f(U.simpangan([r["galat"] for r in g]), 1)]
           for k, g in kelompok(rows, ["titik"]).items()]
    L.tabel("jalur_titik", ["Titik (akhir jalur)", "n", "Galat rata (cm)", "Simpangan (cm)"], isi,
            "Tabel 5b. Galat per titik (penumpukan galat odometri)")


def main():
    global OUT
    ap = argparse.ArgumentParser(description="Rekap hasil pengujian")
    ap.add_argument("--log-robot", nargs="*", default=[], help="file log_robot.csv dari main.py")
    a = ap.parse_args()
    OUT = U.folder_hasil("rekap")
    L = Laporan()
    robot = baca("ringkasan_robot.csv")
    rekap_robot(L, robot)
    rekap_komputasi(L, robot, baca("ringkasan_sistem.csv"), a.log_robot)
    rekap_ai(L, baca("ringkasan_ai.csv"))
    rekap_kendali(L, baca("ringkasan_kendali.csv"))
    rekap_jalur(L)
    L.simpan()
    if plt_() is None:
        print("matplotlib tidak ada -> grafik dilewati (pip install matplotlib, atau jalankan di laptop)")
    print(f"Rekap: {OUT / 'rekap.md'}")
    for p in sorted(OUT.iterdir()):
        print("  ", p.name)


if __name__ == "__main__":
    main()
