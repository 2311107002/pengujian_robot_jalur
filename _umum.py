"""
Bagian bersama untuk semua skrip pengujian.

- Menambahkan folder robot_jalur ke sys.path, supaya config.py, kamera.py, deteksi_latar.py, dll. bisa diimpor
  walaupun skrip dijalankan dari folder pengujian/.
- MonitorSistem: mencatat CPU, RAM, suhu, dan CPU proses Python ini (thread terpisah, membaca /proc, tanpa psutil).
- Fungsi kecil: statistik, simpan CSV ringkasan (baris baru ditambahkan, header dibuat sekali).
"""
import csv
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HASIL = HERE / "hasil"


def folder_hasil(*sub):
    p = HASIL.joinpath(*sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------- statistik
def rata(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else float("nan")


def simpangan(x):
    x = [v for v in x if v is not None]
    if len(x) < 2:
        return 0.0 if x else float("nan")
    m = rata(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def persentil(x, p):
    x = sorted(v for v in x if v is not None)
    if not x:
        return float("nan")
    k = (len(x) - 1) * p / 100
    a, b = int(math.floor(k)), int(math.ceil(k))
    return x[a] + (x[b] - x[a]) * (k - a)


def rmse(x):
    x = [v for v in x if v is not None]
    return math.sqrt(sum(v * v for v in x) / len(x)) if x else float("nan")


def bulat(v, n=2):
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, n)
    return v


def tambah_ringkasan(path, baris: dict):
    """Tambahkan satu baris dict ke CSV. Header ditulis kalau file belum ada.
    Kalau kolom berubah (versi skrip baru), file lama dibiarkan dan baris ditulis ke file _v2."""
    path = Path(path)
    kolom = list(baris.keys())
    if path.exists():
        with open(path, newline="") as f:
            lama = next(csv.reader(f), [])
        if lama != kolom:
            path = path.with_name(path.stem + "_v2" + path.suffix)
    baru = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        if baru:
            w.writeheader()
        w.writerow({k: bulat(v) for k, v in baris.items()})
    return path


# ---------------------------------------------------------------------------- monitor sistem
def _cpu_jiffies():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v), idle


def _proc_jiffies(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            s = f.read()
        bagian = s[s.rfind(")") + 2:].split()
        return int(bagian[11]) + int(bagian[12])          # utime + stime
    except (OSError, IndexError, ValueError):
        return None


def _proc_rss_mb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for baris in f:
                if baris.startswith("VmRSS:"):
                    return int(baris.split()[1]) / 1024
    except OSError:
        pass
    return None


def ram():
    """(persen terpakai, MB terpakai, MB total). Terpakai = MemTotal - MemAvailable."""
    info = {}
    with open("/proc/meminfo") as f:
        for baris in f:
            k, v = baris.split(":")
            info[k] = int(v.split()[0])
    tot, ada = info["MemTotal"], info.get("MemAvailable", info["MemFree"])
    return 100.0 * (tot - ada) / tot, (tot - ada) / 1024, tot / 1024


def suhu():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except (OSError, ValueError):
        return None


def throttled():
    """Hasil 'vcgencmd get_throttled' (0x0 = aman). None kalau bukan Raspberry Pi."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip().split("=")[-1] or None
    except (OSError, subprocess.SubprocessError):
        return None


def arti_throttled(kode):
    if not kode:
        return "tidak diketahui (bukan Pi)"
    try:
        v = int(kode, 16)
    except ValueError:
        return kode
    arti = {0: "tegangan kurang SEKARANG", 1: "frekuensi dibatasi SEKARANG", 2: "throttling SEKARANG",
            3: "batas suhu SEKARANG", 16: "pernah tegangan kurang", 17: "pernah dibatasi frekuensi",
            18: "pernah throttling", 19: "pernah batas suhu"}
    teks = [a for b, a in arti.items() if v >> b & 1]
    return "aman" if not teks else ", ".join(teks)


def cari_pid(kata):
    """PID proses Python lain yang baris perintahnya memuat kata (mis. 'main.py'), selain proses ini.
    Pembungkus (bash, timeout, sudo) dilewati: yang dipilih proses yang program-nya python."""
    for d in sorted(Path("/proc").iterdir(), key=lambda d: int(d.name) if d.name.isdigit() else 0):
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            argv = (d / "cmdline").read_bytes().decode(errors="ignore").split("\0")
        except OSError:
            continue
        cmd = " ".join(argv)
        if kata in cmd and "monitor_sistem" not in cmd and "python" in os.path.basename(argv[0]):
            return int(d.name)
    return None


class MonitorSistem:
    """Thread pencatat. sampel = list dict {t, cpu, cpu_proses, ram, ram_mb, rss_mb, suhu}.
    cpu        = CPU seluruh Pi (%, 100 = semua core penuh)
    cpu_proses = CPU proses yang dipantau (%, 100 = 1 core penuh; Pi 3 punya 4 core -> maks 400)"""

    def __init__(self, interval=0.5, pid=None):
        self.interval, self.pid = interval, pid or os.getpid()
        self.sampel, self._jalan = [], True
        self.hz = os.sysconf("SC_CLK_TCK")
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        tot0, idle0 = _cpu_jiffies()
        p0, t0 = _proc_jiffies(self.pid), time.monotonic()
        while self._jalan:
            time.sleep(self.interval)
            tot1, idle1 = _cpu_jiffies()
            p1, t1 = _proc_jiffies(self.pid), time.monotonic()
            cpu = 100.0 * (1 - (idle1 - idle0) / max(tot1 - tot0, 1))
            cpu_p = None if p0 is None or p1 is None else 100.0 * (p1 - p0) / self.hz / max(t1 - t0, 1e-6)
            r, r_mb, _ = ram()
            self.sampel.append({"t": t1, "cpu": cpu, "cpu_proses": cpu_p, "ram": r, "ram_mb": r_mb,
                                "rss_mb": _proc_rss_mb(self.pid), "suhu": suhu()})
            tot0, idle0, p0, t0 = tot1, idle1, p1, t1

    def ringkas(self, sejak=0.0):
        s = [x for x in self.sampel if x["t"] >= sejak] or self.sampel
        g = lambda k: [x[k] for x in s]
        return {"cpu_rata": rata(g("cpu")), "cpu_maks": max(g("cpu"), default=float("nan")),
                "cpu_proses_rata": rata(g("cpu_proses")), "ram_rata": rata(g("ram")),
                "ram_maks": max(g("ram"), default=float("nan")), "ram_mb_rata": rata(g("ram_mb")),
                "rss_mb_rata": rata(g("rss_mb")),
                "suhu_maks": max([v for v in g("suhu") if v is not None], default=float("nan"))}

    def stop(self):
        self._jalan = False


def tunggu_mundur(detik, teks="mulai"):
    for s in range(int(math.ceil(detik)), 0, -1):
        print(f"\r{teks} dalam {s} s ...   ", end="", flush=True)
        time.sleep(1)
    if detik > 0:
        print()
