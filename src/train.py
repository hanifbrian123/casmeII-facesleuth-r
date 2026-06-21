"""
train.py — FASE 5 + 6 (gabungan)

Satu file untuk dua mode:
  - UJI 1 FOLD  : --test-subject 1   -> latih & evaluasi satu subjek (cepat, untuk debug)
  - LOSO PENUH  : (tanpa --test-subject) -> 26 fold, gabungkan prediksi, metrik final

Default mengikuti paper sebisanya: AdamW, lr 1e-4, batch 64. Epoch 30 (margin di
atas konvergensi yang teramati ~epoch 15-20). Semua bisa di-override via argumen.

Contoh:
  python src/train.py --test-subject 1 --epochs 20        # uji 1 fold
  python src/train.py                                      # LOSO penuh (26 fold)
  python src/train.py --subjects 1 2 3                     # subset (uji loop penuh)
  python src/train.py --epochs 30 --batch-size 64 --num-workers 4
"""
import sys
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from collections import Counter

_here = __import__("pathlib").Path(__file__).resolve().parent
sys.path.append(str(_here))
sys.path.append(str(_here / "models"))
import config as C
from dataset import CASME2Dataset
from models.facesleuth_r import FaceSleuthR
from models.metrics import compute_metrics


def class_weights(labels, num_classes):
    """Bobot inversely-proportional terhadap frekuensi kelas (untuk weighted CE).
    Dihitung HANYA dari data train fold ini -> tanpa kebocoran."""
    counts = Counter(labels)
    total = len(labels)
    w = torch.ones(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        n = counts.get(c, 0)
        w[c] = total / (num_classes * n) if n > 0 else 0.0
    return w


def run_fold(ds, test_subject, epochs, batch_size, lr, num_workers, device, verbose):
    """Latih satu fold LOSO, kembalikan (y_true, y_pred, thetas) untuk subjek test."""
    train_idx, test_idx = ds.loso_split(test_subject)
    train_set, test_set = Subset(ds, train_idx), Subset(ds, test_idx)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    train_labels = [ds.df.iloc[i]["label_idx"] for i in train_idx]
    w = class_weights(train_labels, C.NUM_CLASSES).to(device)

    model = FaceSleuthR(num_classes=C.NUM_CLASSES, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    print(f"[fold sub{test_subject:02d}] train={len(train_idx)} test={len(test_idx)} "
          f"| weights={[round(float(x),2) for x in w]}")

    loss_history = []  # train_loss tiap epoch (untuk kurva training di skripsi)
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["appearance"].to(device), batch["motion"].to(device))
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            optimizer.step()
            running += loss.item() * batch["label"].size(0)
        epoch_loss = running / len(train_set)
        loss_history.append(epoch_loss)

        # Selalu cetak progress epoch (ringkas: tiap 5 epoch + epoch pertama & terakhir).
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            line = f"    epoch {epoch:3d} | train_loss {epoch_loss:.4f}"
            # Evaluasi test tiap epoch hanya di mode verbose (1 fold) agar LOSO penuh tetap cepat.
            if verbose:
                model.eval()
                yt, yp = [], []
                with torch.no_grad():
                    for b in test_loader:
                        lo = model(b["appearance"].to(device), b["motion"].to(device))
                        yp.extend(lo.argmax(1).cpu().tolist()); yt.extend(b["label"].tolist())
                m = compute_metrics(yt, yp, C.NUM_CLASSES)
                line += f" | test ACC {m['ACC']:.3f} UF1 {m['UF1']:.3f} UAR {m['UAR']:.3f}"
            print(line)

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for b in test_loader:
            lo = model(b["appearance"].to(device), b["motion"].to(device))
            y_pred.extend(lo.argmax(1).cpu().tolist()); y_true.extend(b["label"].tolist())
    return y_true, y_pred, model.motion.thetas(), loss_history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-subject", type=int, default=None,
                    help="jika diisi -> jalankan HANYA fold ini (mode uji/debug)")
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="subset subjek untuk LOSO (default: semua 26)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    print(f"[device] {device} | epochs={args.epochs} batch={args.batch_size} "
          f"workers={args.num_workers}")

    ds = CASME2Dataset()

    # ---------------- MODE 1: uji satu fold ----------------
    if args.test_subject is not None:
        run_fold(ds, args.test_subject, args.epochs, args.batch_size,
                 args.lr, args.num_workers, device, verbose=True)
        print("\n[OK] Satu fold selesai. Kalau loss turun & tanpa error, siap LOSO penuh.")
        return

    # ---------------- MODE 2: LOSO penuh ----------------
    subjects = args.subjects if args.subjects else ds.subjects()
    print(f"[loso] menjalankan {len(subjects)} fold: {subjects}")

    all_true, all_pred, per_fold = [], [], []
    loss_records = []  # riwayat train_loss tiap epoch, semua fold (untuk kurva)
    t0 = time.time()
    for k, subj in enumerate(subjects, 1):
        print(f"\n[{k:2d}/{len(subjects)}] === fold sub{subj:02d} ===")
        ft, fp, _, loss_hist = run_fold(ds, subj, args.epochs, args.batch_size,
                                        args.lr, args.num_workers, device, verbose=False)
        all_true.extend(ft); all_pred.extend(fp)
        m = compute_metrics(ft, fp, C.NUM_CLASSES)
        per_fold.append({"subject": subj, "n_test": len(ft), **m})
        for ep, lv in enumerate(loss_hist, 1):
            loss_records.append({"subject": subj, "epoch": ep, "train_loss": lv})
        print(f"  -> sub{subj:02d} n={len(ft):2d} "
              f"| ACC {m['ACC']:.3f} UF1 {m['UF1']:.3f} UAR {m['UAR']:.3f}")
    elapsed = time.time() - t0

    final = compute_metrics(all_true, all_pred, C.NUM_CLASSES)
    print("\n" + "=" * 60)
    print(f"[FINAL] gabungan {len(all_true)} prediksi dari {len(subjects)} fold")
    print(f"        ACC = {final['ACC']:.4f}")
    print(f"        UF1 = {final['UF1']:.4f}   <- metrik utama")
    print(f"        UAR = {final['UAR']:.4f}")
    print(f"        waktu total: {elapsed/60:.1f} menit")
    print("=" * 60)

    out_dir = C.PROJECT_ROOT / "experiments"
    out_dir.mkdir(exist_ok=True)
    run_dir = out_dir / time.strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir()
    pd.DataFrame(per_fold).to_csv(run_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(loss_records).to_csv(run_dir / "loss_history.csv", index=False)
    np.savez(run_dir / "predictions.npz",
             y_true=np.array(all_true), y_pred=np.array(all_pred))
    with open(run_dir / "summary.json", "w") as f:
        json.dump({"final": final, "config": vars(args), "elapsed_min": elapsed/60},
                  f, indent=2)

    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_true, all_pred, labels=list(range(C.NUM_CLASSES)))
        names = [C.IDX_TO_LABEL[i] for i in range(C.NUM_CLASSES)]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(C.NUM_CLASSES)); ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_yticks(range(C.NUM_CLASSES)); ax.set_yticklabels(names)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya")
        ax.set_title(f"Confusion Matrix (UF1={final['UF1']:.3f})")
        for i in range(C.NUM_CLASSES):
            for j in range(C.NUM_CLASSES):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max()/2 else "black")
        plt.colorbar(im); plt.tight_layout()
        plt.savefig(run_dir / "confusion_matrix.png", dpi=120)
        print(f"[saved] hasil tersimpan di: {run_dir}")
    except Exception as e:
        print(f"[warn] gagal membuat confusion matrix: {e}")


if __name__ == "__main__":
    main()
