"""
dataset.py — FASE 3

Membungkus data jadi PyTorch Dataset dan menyediakan logika split LOSO.

Tiap item mengembalikan dict:
  - "appearance": tensor [6, 224, 224]  (onset RGB + apex RGB, dinormalisasi ImageNet)
  - "motion"    : tensor [3, 224, 224]  (flow-x, flow-y, magnitude, di-resize)
  - "label"     : int (0..4)
  - "subject"   : int (untuk verifikasi LOSO)

Fungsi loso_split(test_subject) mengembalikan (train_idx, test_idx).

Jalankan langsung untuk uji milestone:  python src/dataset.py
"""
import sys
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

IMG_SIZE = 224
# Statistik ImageNet (untuk normalisasi appearance, karena backbone pretrained ImageNet).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_rgb_norm(path):
    """Baca gambar BGR -> RGB, resize 224, skala [0,1], normalisasi ImageNet. -> (224,224,3)"""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Gagal baca: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img


def _load_flow(path):
    """Muat flow .npy (H,W,3), resize ke 224. -> (224,224,3) float32.
    Flow TIDAK dinormalisasi ImageNet (ia bukan citra RGB); dibiarkan apa adanya."""
    flow = np.load(path).astype(np.float32)
    flow = cv2.resize(flow, (IMG_SIZE, IMG_SIZE))  # resize menjaga 3 channel
    return flow


class CASME2Dataset(Dataset):
    def __init__(self, manifest_csv=C.MANIFEST_CSV):
        self.df = pd.read_csv(manifest_csv).reset_index(drop=True)
        if "flow_path" not in self.df.columns:
            raise RuntimeError("flow_path belum ada di manifest. Jalankan preprocess.py dulu.")
        # buang baris tanpa flow (jaga-jaga)
        self.df = self.df[self.df["flow_path"].astype(str) != ""].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]

        onset = _load_rgb_norm(r["onset_path"])         # (224,224,3)
        apex  = _load_rgb_norm(r["apex_path"])          # (224,224,3)
        appearance = np.concatenate([onset, apex], axis=-1)  # (224,224,6)

        motion = _load_flow(r["flow_path"])             # (224,224,3)

        # HWC -> CHW untuk PyTorch
        appearance = torch.from_numpy(appearance).permute(2, 0, 1).float()  # [6,224,224]
        motion     = torch.from_numpy(motion).permute(2, 0, 1).float()      # [3,224,224]

        return {
            "appearance": appearance,
            "motion":     motion,
            "label":      int(r["label_idx"]),
            "subject":    int(r["subject"]),
        }

    # ----------------------------------------------------------------- LOSO
    def loso_split(self, test_subject: int):
        """Kembalikan (train_idx, test_idx) untuk satu fold LOSO.
        test_idx = semua sampel test_subject; train_idx = sisanya."""
        subjects = self.df["subject"].values
        test_idx  = np.where(subjects == test_subject)[0].tolist()
        train_idx = np.where(subjects != test_subject)[0].tolist()
        return train_idx, test_idx

    def subjects(self):
        """Daftar subjek unik yang punya sampel (untuk loop LOSO)."""
        return sorted(self.df["subject"].unique().tolist())


# --------------------------------------------------------------------------
# UJI MILESTONE FASE 3
# --------------------------------------------------------------------------
if __name__ == "__main__":
    from torch.utils.data import DataLoader, Subset

    ds = CASME2Dataset()
    print(f"[load] dataset: {len(ds)} sampel, {len(ds.subjects())} subjek")

    # 1) cek bentuk satu batch
    loader = DataLoader(ds, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print("\n[batch] bentuk tensor:")
    print(f"   appearance : {tuple(batch['appearance'].shape)}  (harusnya [4, 6, 224, 224])")
    print(f"   motion     : {tuple(batch['motion'].shape)}      (harusnya [4, 3, 224, 224])")
    print(f"   label      : {tuple(batch['label'].shape)}        nilai: {batch['label'].tolist()}")
    print(f"   appearance range: [{batch['appearance'].min():.2f}, {batch['appearance'].max():.2f}]")
    print(f"   motion range    : [{batch['motion'].min():.2f}, {batch['motion'].max():.2f}]")

    # 2) cek LOSO tidak bocor — uji untuk subjek 1
    train_idx, test_idx = ds.loso_split(test_subject=1)
    train_subj = set(ds.df.iloc[train_idx]["subject"].tolist())
    test_subj  = set(ds.df.iloc[test_idx]["subject"].tolist())
    print(f"\n[LOSO fold=sub01] train={len(train_idx)} sampel, test={len(test_idx)} sampel")
    print(f"   subjek di train: {sorted(train_subj)[:5]}... (total {len(train_subj)})")
    print(f"   subjek di test : {sorted(test_subj)}")
    leak = train_subj & test_subj
    print(f"   bocor? subjek di train DAN test: {leak if leak else 'TIDAK ADA (bagus)'}")

    # 3) cek total sampel utuh di tiap fold (train + test = total)
    assert len(train_idx) + len(test_idx) == len(ds), "train+test != total!"
    assert not leak, "KEBOCORAN: subjek test muncul di train!"
    print("\n[OK] Fase 3 lulus: bentuk tensor benar & LOSO tidak bocor.")