"""
visualize_flow.py — UJI MILESTONE FASE 2

Visualisasikan optical flow beberapa sampel sebagai gambar HSV berwarna,
berdampingan dengan frame onset & apex-nya. Tujuannya memastikan flow
menangkap gerakan di area wajah yang masuk akal (sekitar alis/bibir),
bukan noise acak.

Jalankan:  python src/visualize_flow.py
Output  :  data/flow_preview.png
"""
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

N_SAMPLES = 10  # berapa sampel ditampilkan


def flow_to_color(flow):
    """Ubah flow (H,W,3: x,y,mag) jadi gambar berwarna HSV: hue=arah, value=magnitude."""
    fx, fy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy)
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2          # hue = arah gerak
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)  # terang = gerak besar
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def run():
    df = pd.read_csv(C.MANIFEST_CSV)
    if "flow_path" not in df.columns:
        raise RuntimeError("Kolom flow_path belum ada. Jalankan preprocess.py dulu.")

    df = df[df["flow_path"] != ""].reset_index(drop=True)
    # Ambil sampel dari kelas berbeda kalau bisa, supaya preview beragam.
    sample = df.groupby("label_str", group_keys=False).head(1).head(N_SAMPLES)

    fig, axes = plt.subplots(len(sample), 3, figsize=(9, 3 * len(sample)))
    if len(sample) == 1:
        axes = axes[None, :]

    for i, (_, r) in enumerate(sample.iterrows()):
        onset = cv2.cvtColor(cv2.imread(r["onset_path"]), cv2.COLOR_BGR2RGB)
        apex  = cv2.cvtColor(cv2.imread(r["apex_path"]),  cv2.COLOR_BGR2RGB)
        flow  = np.load(r["flow_path"])
        flow_rgb = flow_to_color(flow)

        axes[i, 0].imshow(onset);    axes[i, 0].set_title(f"onset\n{r['label_str']}")
        axes[i, 1].imshow(apex);     axes[i, 1].set_title("apex")
        axes[i, 2].imshow(flow_rgb); axes[i, 2].set_title("TV-L1 flow")
        for a in axes[i]:
            a.axis("off")

    plt.tight_layout()
    out = C.DATA_DIR / "flow_preview.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print(f"[done] preview disimpan: {out}")
    print("[cek]  Buka gambar itu. Flow yang sehat menunjukkan area terang/berwarna")
    print("       terkonsentrasi di wilayah wajah yang bergerak (alis, mata, bibir),")
    print("       bukan bertaburan acak di seluruh frame.")


if __name__ == "__main__":
    run()