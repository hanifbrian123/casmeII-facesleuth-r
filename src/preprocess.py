"""
preprocess.py — FASE 2

Untuk tiap sampel di manifest_5class.csv:
  1. baca frame onset & apex (grayscale)
  2. hitung TV-L1 optical flow onset -> apex
  3. bentuk array 3-channel (flow-x, flow-y, magnitude)
  4. simpan ke data/flow/sub{XX}/{clip}.npy

Menyimpan flow di awal jauh lebih efisien daripada menghitung ulang tiap epoch.

Jalankan:  python src/preprocess.py
Output  :  data/flow/...  (+ tambah kolom flow_path ke manifest)

Catatan: TV-L1 (cv2.optflow.DualTVL1OpticalFlow) butuh opencv-contrib-python.
"""
import sys
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


def make_tvl1():
    """Bikin objek TV-L1. Nama API berbeda antar versi OpenCV; coba keduanya."""
    if hasattr(cv2, "optflow") and hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        return cv2.optflow.DualTVL1OpticalFlow_create()
    if hasattr(cv2, "DualTVL1OpticalFlow_create"):
        return cv2.DualTVL1OpticalFlow_create()
    raise RuntimeError(
        "TV-L1 tidak tersedia. Pastikan 'opencv-contrib-python' terpasang "
        "(bukan 'opencv-python' biasa)."
    )


def read_gray(path):
    """Baca gambar sebagai grayscale; raise kalau gagal (file korup/hilang)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Gagal baca gambar: {path}")
    return img


def compute_flow(tvl1, onset_gray, apex_gray):
    """
    Hitung optical flow onset -> apex, kembalikan array (H, W, 3) float32:
    channel 0 = flow-x, channel 1 = flow-y, channel 2 = magnitude.
    """
    # Pastikan ukuran kedua frame sama (jaga-jaga kalau crop tak konsisten).
    if onset_gray.shape != apex_gray.shape:
        apex_gray = cv2.resize(apex_gray, (onset_gray.shape[1], onset_gray.shape[0]))

    flow = tvl1.calc(onset_gray, apex_gray, None)  # (H, W, 2): [...,0]=x, [...,1]=y
    fx, fy = flow[..., 0], flow[..., 1]
    mag = np.sqrt(fx ** 2 + fy ** 2)
    out = np.stack([fx, fy, mag], axis=-1).astype(np.float32)
    return out


def run():
    if not C.MANIFEST_CSV.exists():
        raise FileNotFoundError(
            f"Manifest belum ada: {C.MANIFEST_CSV}. Jalankan build_manifest.py dulu."
        )

    df = pd.read_csv(C.MANIFEST_CSV)
    print(f"[load] {len(df)} sampel dari manifest")

    tvl1 = make_tvl1()
    C.FLOW_DIR.mkdir(parents=True, exist_ok=True)

    flow_paths, failed = [], []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="TV-L1 flow"):
        subject, clip = int(r["subject"]), str(r["clip"])
        out_dir = C.FLOW_DIR / C.subject_dirname(subject)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{clip}.npy"

        try:
            onset = read_gray(r["onset_path"])
            apex  = read_gray(r["apex_path"])
            flow  = compute_flow(tvl1, onset, apex)
            np.save(out_path, flow)
            flow_paths.append(str(out_path))
        except Exception as e:
            failed.append((subject, clip, str(e)))
            flow_paths.append("")

    df["flow_path"] = flow_paths
    df.to_csv(C.MANIFEST_CSV, index=False)

    # ------------------------------------------------------------------ report
    ok = sum(1 for p in flow_paths if p)
    print("\n" + "=" * 60)
    print(f"[done] flow tersimpan untuk {ok}/{len(df)} sampel di {C.FLOW_DIR}")
    print(f"[done] kolom 'flow_path' ditambahkan ke {C.MANIFEST_CSV.name}")
    if failed:
        print(f"[warn] {len(failed)} sampel gagal:")
        for s in failed:
            print(f"        sub{s[0]:02d} {s[1]}: {s[2]}")

    # Statistik kewarasan dari satu sampel: bentuk & rentang nilai.
    first_ok = next((p for p in flow_paths if p), None)
    if first_ok:
        arr = np.load(first_ok)
        print(f"\n[check] contoh flow shape: {arr.shape}  dtype: {arr.dtype}")
        print(f"[check] rentang flow-x: [{arr[...,0].min():.2f}, {arr[...,0].max():.2f}]")
        print(f"[check] rentang mag   : [{arr[...,2].min():.2f}, {arr[...,2].max():.2f}]")
    print("=" * 60)


if __name__ == "__main__":
    run()