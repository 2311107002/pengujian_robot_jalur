"""
PENGUJIAN AI: Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95 dari model NCNN YANG DIPAKAI ROBOT.

Butuh gambar berlabel format YOLO (txt per gambar: "kelas cx cy w h", ternormalisasi), misalnya:
  - folder test/valid dari export Roboflow (YOLOv8)  -> pakai --data data.yaml
  - frame dari uji_robot.py --simpan-frame yang sudah kamu labeli (Roboflow / labelImg / CVAT, export YOLO)
Tidak butuh PyTorch / Ultralytics: cukup numpy, opencv, ncnn, pyyaml (sudah ada di Pi untuk robot).
Bisa dijalankan di Pi atau di laptop (pip install ncnn opencv-python numpy pyyaml matplotlib).

Contoh (dari folder robot_jalur):
  python pengujian/uji_ai.py --model models/daun_mark --data ~/dataset/data.yaml --split test
  python pengujian/uji_ai.py --model models/daun_192x256 --data ~/dataset/data.yaml --split test
  python pengujian/uji_ai.py --model models/daun_mark --gambar ~/label_frame/images --per-kondisi

Cara hitung (sama dengan cara Ultralytics):
  - Prediksi dicocokkan ke kotak label kelas yang sama, urut dari skor tertinggi, IoU >= ambang.
  - Precision = TP / (TP + FP), Recall = TP / (TP + FN), F1 = 2PR / (P + R), pada conf operasional robot
    (CONF_DAUN / CONF_MARK di config.py) dan pada conf dengan F1 terbaik.
  - AP = luas di bawah kurva precision-recall (interpolasi 101 titik). mAP@0.5 = rata-rata AP semua kelas pada IoU 0.5,
    mAP@0.5:0.95 = rata-rata pada IoU 0.50, 0.55, ..., 0.95.
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import _umum as U
import cv2
import numpy as np
import yaml

import config as C
from deteksi import NcnnYolo

EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IOU_T = np.linspace(0.5, 0.95, 10)
POLA_KONDISI = re.compile(r"\d{8}_\d{6}_(.+?)_u\d+_\d{5}")   # nama frame uji_robot.py (akhiran Roboflow _jpg.rf.xxx boleh)


def baca_data_yaml(path, split):
    path = Path(path).expanduser()
    d = yaml.safe_load(open(path))
    names = d["names"]
    names = {i: n for i, n in enumerate(names)} if isinstance(names, list) else {int(k): v for k, v in names.items()}
    kandidat = [split] + (["val", "valid"] if split in ("val", "valid") else [])
    rel = next((d[k] for k in kandidat if d.get(k)), None)
    if rel is None:
        raise SystemExit(f"data.yaml tidak punya bagian '{split}' (ada: {[k for k in d if k in ('train', 'val', 'valid', 'test')]})")
    rel = rel[0] if isinstance(rel, list) else rel
    dasar = Path(d.get("path", path.parent)).expanduser()
    if not dasar.is_absolute():
        dasar = (path.parent / dasar).resolve()
    calon = [dasar / rel, path.parent / rel, (path.parent / rel.replace("../", "")).resolve()]
    folder = next((c for c in calon if c.exists()), None)
    if folder is None:
        raise SystemExit("Folder gambar tidak ditemukan. Dicoba:\n  " + "\n  ".join(map(str, calon)))
    return folder, names


def folder_label(folder_gambar):
    s = str(folder_gambar)
    if "/images" in s:
        return Path(s[::-1].replace("/images"[::-1], "/labels"[::-1], 1)[::-1])
    return Path(folder_gambar)


def baca_label(path, W, H):
    out = []
    if path.exists():
        for baris in path.read_text().split("\n"):
            v = baris.split()
            if len(v) >= 5:
                c, cx, cy, w, h = int(float(v[0])), *map(float, v[1:5])
                out.append((c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def iou_matriks(a, b):
    """a (N,4), b (M,4) xyxy -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    ix = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    iy = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    i = ix * iy
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - i
    return i / np.maximum(ua, 1e-9)


def cocokkan(pred, gt):
    """pred list (cls, skor, x1..y2), gt list (cls, x1..y2) satu gambar -> tp (Npred, 10) bool."""
    tp = np.zeros((len(pred), len(IOU_T)), bool)
    if not pred or not gt:
        return tp
    urut = np.argsort([-p[1] for p in pred])
    iou = iou_matriks([p[2:] for p in pred], [g[1:] for g in gt])
    sama = np.array([[p[0] == g[0] for g in gt] for p in pred])
    iou = np.where(sama, iou, 0.0)
    for j, t in enumerate(IOU_T):
        dipakai = np.zeros(len(gt), bool)
        for i in urut:
            kand = np.where(~dipakai & (iou[i] >= t))[0]
            if len(kand):
                k = kand[np.argmax(iou[i, kand])]
                dipakai[k], tp[i, j] = True, True
    return tp


def hitung_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x) if hasattr(np, "trapezoid") else np.trapz(np.interp(x, mrec, mpre), x))


def evaluasi(data, kelas_ids, conf_op):
    """data = list (pred, gt, tp). Hasil per kelas: dict."""
    hasil = {}
    for c in kelas_ids:
        skor, tps, n_gt = [], [], 0
        for pred, gt, tp in data:
            n_gt += sum(1 for g in gt if g[0] == c)
            for i, p in enumerate(pred):
                if p[0] == c:
                    skor.append(p[1])
                    tps.append(tp[i])
        skor = np.array(skor)
        tps = np.array(tps, dtype=bool).reshape(-1, len(IOU_T))
        urut = np.argsort(-skor)
        skor, tps = skor[urut], tps[urut]
        ctp = np.cumsum(tps, 0)
        cfp = np.cumsum(~tps, 0)
        rec = ctp / max(n_gt, 1)
        pre = ctp / np.maximum(ctp + cfp, 1e-9)
        ap = [hitung_ap(rec[:, j], pre[:, j]) for j in range(len(IOU_T))] if len(skor) and n_gt else [0.0] * len(IOU_T)
        # P, R, F1 pada conf operasional (IoU 0.5)
        k = int(np.sum(skor >= conf_op[c]))
        tp_op = int(ctp[k - 1, 0]) if k else 0
        P = tp_op / k if k else 0.0
        R = tp_op / n_gt if n_gt else 0.0
        F1 = 2 * P * R / (P + R) if P + R else 0.0
        # F1 terbaik di seluruh ambang conf
        if len(skor):
            f1s = 2 * pre[:, 0] * rec[:, 0] / np.maximum(pre[:, 0] + rec[:, 0], 1e-9)
            b = int(np.argmax(f1s))
            best = dict(conf=float(skor[b]), P=float(pre[b, 0]), R=float(rec[b, 0]), F1=float(f1s[b]))
        else:
            best = dict(conf=float("nan"), P=0.0, R=0.0, F1=0.0)
        hasil[c] = dict(n_gt=n_gt, n_pred_op=k, TP=tp_op, FP=k - tp_op, FN=n_gt - tp_op, P=P, R=R, F1=F1,
                        best=best, ap50=ap[0], ap5095=float(np.mean(ap)), kurva=(rec[:, 0], pre[:, 0], skor))
    return hasil


def matriks_konfusi(data, kelas_ids, conf_op, iou_t=0.5):
    """Baris = prediksi, kolom = sebenarnya, indeks terakhir = latar (background)."""
    idx = {c: i for i, c in enumerate(kelas_ids)}
    n = len(kelas_ids)
    cm = np.zeros((n + 1, n + 1), int)
    for pred, gt, _ in data:
        pred = [p for p in pred if p[0] in idx and p[1] >= conf_op[p[0]]]
        gt = [g for g in gt if g[0] in idx]
        iou = iou_matriks([p[2:] for p in pred], [g[1:] for g in gt])
        mp, mg = set(), set()
        for i, j in sorted(((i, j) for i in range(len(pred)) for j in range(len(gt)) if iou[i, j] >= iou_t),
                           key=lambda ij: -iou[ij]):
            if i not in mp and j not in mg:
                mp.add(i)
                mg.add(j)
                cm[idx[pred[i][0]], idx[gt[j][0]]] += 1
        for j, g in enumerate(gt):
            if j not in mg:
                cm[n, idx[g[0]]] += 1
        for i, p in enumerate(pred):
            if i not in mp:
                cm[idx[p[0]], n] += 1
    return cm


def main():
    ap = argparse.ArgumentParser(description="Precision / Recall / F1 / mAP model NCNN robot")
    ap.add_argument("--model", default=C.MODEL_DIR, help="folder model NCNN (berisi model.ncnn.param/bin, metadata.yaml)")
    ap.add_argument("--data", default=None, help="data.yaml dataset (format Roboflow / Ultralytics)")
    ap.add_argument("--split", default="test", help="bagian data.yaml: test / val / valid")
    ap.add_argument("--gambar", default=None, help="atau langsung folder gambar (label di ../labels atau folder yang sama)")
    ap.add_argument("--label", default=None, help="folder label (kalau tidak di tempat bawaan)")
    ap.add_argument("--conf", type=float, default=None, help="conf operasional (bawaan: CONF_DAUN / CONF_MARK di config)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--per-kondisi", action="store_true", help="hitung juga per kondisi (nama frame dari uji_robot.py)")
    ap.add_argument("--visual", type=int, default=0, help="simpan N gambar dengan kotak label (biru) & prediksi (hijau)")
    a = ap.parse_args()

    root = U.ROOT
    model_dir = Path(a.model) if Path(a.model).is_absolute() else root / a.model
    net = NcnnYolo(model_dir, a.threads)
    nama_model = net.names
    if a.data:
        folder, nama_data = baca_data_yaml(a.data, a.split)
    elif a.gambar:
        folder, nama_data = Path(a.gambar).expanduser(), dict(nama_model)
    else:
        raise SystemExit("Isi --data data.yaml atau --gambar folder")
    flabel = Path(a.label).expanduser() if a.label else folder_label(folder)
    # kelas dataset -> kelas model, dicocokkan lewat NAMA
    ke_model = {}
    for i, n in nama_data.items():
        m = next((k for k, v in nama_model.items() if v.lower() == str(n).lower()), None)
        if m is None:
            print(f"PERINGATAN: kelas dataset '{n}' tidak ada di model {list(nama_model.values())} -> diabaikan")
        else:
            ke_model[i] = m
    kelas_ids = sorted(set(ke_model.values()))
    conf_bawaan = {"daun": C.CONF_DAUN, "mark": C.CONF_MARK}
    conf_op = {c: a.conf if a.conf is not None else conf_bawaan.get(nama_model[c], 0.25) for c in kelas_ids}

    gambar = sorted(p for p in folder.iterdir() if p.suffix.lower() in EKSTENSI)
    if not gambar:
        raise SystemExit(f"Tidak ada gambar di {folder}")
    print(f"Model {model_dir.name} (input {net.in_w}x{net.in_h}) | {len(gambar)} gambar dari {folder}\n"
          f"label dari {flabel} | kelas dinilai: {[nama_model[c] for c in kelas_ids]} | conf operasional "
          + ", ".join(f"{nama_model[c]} {conf_op[c]:.2f}" for c in kelas_ids))

    data, grup, ms, tanpa_label = [], defaultdict(list), [], 0
    fvis = U.folder_hasil("ai", "visual", model_dir.name) if a.visual else None
    for n_img, p in enumerate(gambar):
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        lp = flabel / (p.stem + ".txt")
        tanpa_label += not lp.exists()
        gt = [(ke_model[g[0]], *g[1:]) for g in baca_label(lp, W, H) if g[0] in ke_model]
        t = time.perf_counter()
        pred = [d for d in net(img, conf=0.001, iou=C.IOU_NMS) if d[0] in kelas_ids]
        ms.append((time.perf_counter() - t) * 1000)
        item = (pred, gt, cocokkan(pred, gt))
        data.append(item)
        m = POLA_KONDISI.search(p.stem)
        grup[m.group(1) if m else "lainnya"].append(item)
        if fvis and n_img < a.visual:
            for c, x1, y1, x2, y2 in gt:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 120, 0), 2)
            for c, s, x1, y1, x2, y2 in pred:
                if s >= conf_op[c]:
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (40, 220, 40), 1)
                    cv2.putText(img, f"{nama_model[c]} {s:.2f}", (int(x1), max(int(y1) - 3, 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 220, 40), 1, cv2.LINE_AA)
            cv2.imwrite(str(fvis / p.name), img)
        if n_img % 20 == 0:
            print(f"\r{n_img + 1}/{len(gambar)} gambar ...", end="", flush=True)
    print(f"\r{len(data)} gambar dinilai, rata-rata inferensi {U.rata(ms):.0f} ms/gambar"
          + (f" | {tanpa_label} gambar tanpa file label (dianggap tidak ada objek)" if tanpa_label else ""))

    kelompok = [("semua", data)] + (sorted(grup.items()) if a.per_kondisi else [])
    nama_data_str = str(a.data or folder)
    ringkas_json = {}
    for nama_k, isi in kelompok:
        hasil = evaluasi(isi, kelas_ids, conf_op)
        print(f"\n=== {nama_k} ({len(isi)} gambar) ===")
        print(f"{'kelas':8s} {'label':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}   {'mAP50':>6s} {'mAP50-95':>8s}   "
              f"| F1 terbaik (conf)")
        for c, h in hasil.items():
            b = h["best"]
            if h["n_gt"] == 0:
                print(f"{nama_model[c]:8s} {0:6d}   (tidak ada label kelas ini -> tidak dinilai; prediksi salah = "
                      f"{h['n_pred_op']} FP)")
                continue
            print(f"{nama_model[c]:8s} {h['n_gt']:6d} {h['P']:6.3f} {h['R']:6.3f} {h['F1']:6.3f}   {h['ap50']:6.3f} "
                  f"{h['ap5095']:8.3f}   | {b['F1']:.3f} ({b['conf']:.2f})")
        dinilai = [h for h in hasil.values() if h["n_gt"] > 0]      # seperti Ultralytics: kelas tanpa label tidak dirata
        if len(dinilai) > 1:
            rt = lambda k: float(np.mean([h[k] for h in dinilai]))
            print(f"{'semua':8s} {sum(h['n_gt'] for h in dinilai):6d} {rt('P'):6.3f} {rt('R'):6.3f} {rt('F1'):6.3f}   "
                  f"{rt('ap50'):6.3f} {rt('ap5095'):8.3f}")
        for c, h in hasil.items():
            if h["n_gt"] == 0:
                continue
            U.tambah_ringkasan(U.HASIL / "ringkasan_ai.csv", {
                "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model_dir.name, "data": nama_data_str,
                "split": a.split if a.data else "", "kelompok": nama_k, "kelas": nama_model[c], "n_gambar": len(isi),
                "n_label": h["n_gt"], "conf": conf_op[c], "TP": h["TP"], "FP": h["FP"], "FN": h["FN"],
                "precision": h["P"], "recall": h["R"], "f1": h["F1"], "mAP50": h["ap50"], "mAP50_95": h["ap5095"],
                "conf_f1_terbaik": h["best"]["conf"], "p_f1_terbaik": h["best"]["P"], "r_f1_terbaik": h["best"]["R"],
                "f1_terbaik": h["best"]["F1"], "ms_per_gambar": U.rata(ms)})
            ringkas_json.setdefault(nama_k, {})[nama_model[c]] = {k: v for k, v in h.items() if k != "kurva"}
        if nama_k == "semua":
            cm = matriks_konfusi(isi, kelas_ids, conf_op)
            label_cm = [nama_model[c] for c in kelas_ids] + ["latar"]
            print("\nMatriks konfusi (baris = prediksi, kolom = sebenarnya, IoU 0.5):")
            print(" " * 9 + "".join(f"{n:>8s}" for n in label_cm))
            for i, n in enumerate(label_cm):
                print(f"{n:>9s}" + "".join(f"{v:8d}" for v in cm[i]))
            ringkas_json["matriks_konfusi"] = {"label": label_cm, "nilai": cm.tolist()}
            gambar_kurva(hasil, nama_model, model_dir.name, cm, label_cm)
    out = U.folder_hasil("ai") / f"{model_dir.name}_{Path(nama_data_str).stem}_{a.split}.json"
    json.dump(ringkas_json, open(out, "w"), indent=1, default=float)
    print(f"\nRingkasan: {U.HASIL / 'ringkasan_ai.csv'} | detail: {out}")


def gambar_kurva(hasil, nama_model, nama, cm, label_cm):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib tidak ada -> grafik PR dilewati; pip install matplotlib)")
        return
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for c, h in hasil.items():
        rec, pre, skor = h["kurva"]
        if len(rec) and h["n_gt"]:
            ax[0].plot(rec, np.flip(np.maximum.accumulate(np.flip(pre))), label=f"{nama_model[c]} AP50 {h['ap50']:.3f}")
            f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-9)
            ax[1].plot(skor, f1, label=nama_model[c])
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Kurva Precision-Recall (IoU 0.5)", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].set(xlabel="Confidence", ylabel="F1", title="F1 vs confidence", xlim=(0, 1), ylim=(0, 1.02))
    for x in ax[:2]:
        x.grid(alpha=0.3)
        x.legend()
    ax[2].imshow(cm, cmap="Blues")
    ax[2].set_xticks(range(len(label_cm)), label_cm)
    ax[2].set_yticks(range(len(label_cm)), label_cm)
    ax[2].set(xlabel="Sebenarnya", ylabel="Prediksi", title="Matriks konfusi")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax[2].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    p = U.folder_hasil("ai") / f"kurva_{nama}.png"
    fig.savefig(p, dpi=130)
    print(f"Grafik: {p}")


if __name__ == "__main__":
    main()
