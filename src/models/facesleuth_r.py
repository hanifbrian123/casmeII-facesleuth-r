"""
models/facesleuth_r.py — FASE 4d

Model utuh FaceSleuth-R (adaptasi kita):
  - Motion Stream    : ResNet-18 + 4 SOA  -> peta [B,512,7,7] -> pool -> [B,512]
  - Appearance Stream: Swin-Tiny (FPF)     -> vektor [B,768]
  - Fusion           : proyeksikan keduanya ke fusion_dim, JUMLAHKAN elemen
                       (element-wise addition, sesuai prinsip paper; dilakukan
                        di ruang vektor karena detail implementasi tak dispesifikasikan)
  - Classifier       : -> 5 logit (happiness, disgust, surprise, repression, others)

Input : appearance [B,6,224,224], motion [B,3,224,224]
Output : logits [B, 5]
"""
import sys
import torch
import torch.nn as nn

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
from motion_stream import MotionStream
from appearance_stream import AppearanceStream


class FaceSleuthR(nn.Module):
    def __init__(self, num_classes: int = 5, fusion_dim: int = 512,
                 pretrained: bool = True, dropout: float = 0.5):
        super().__init__()
        self.motion = MotionStream(pretrained=pretrained)
        self.appearance = AppearanceStream(pretrained=pretrained, in_chans=6)

        self.motion_pool = nn.AdaptiveAvgPool2d(1)  # [B,512,7,7] -> [B,512,1,1]

        # Proyeksi ke dimensi fusi bersama (menyamakan 512 dan 768).
        self.motion_proj = nn.Linear(self.motion.out_channels, fusion_dim)   # 512 -> fusion_dim
        self.appear_proj = nn.Linear(self.appearance.num_features, fusion_dim)  # 768 -> fusion_dim

        # Classifier dengan dropout (regularisasi penting untuk data kecil).
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, appearance, motion):
        # --- Motion Stream ---
        m = self.motion(motion)                 # [B,512,7,7]
        m = self.motion_pool(m).flatten(1)      # [B,512]
        m = self.motion_proj(m)                 # [B,fusion_dim]

        # --- Appearance Stream ---
        a = self.appearance(appearance)         # [B,768]
        a = self.appear_proj(a)                 # [B,fusion_dim]

        # --- Fusion: element-wise addition ---
        fused = m + a                           # [B,fusion_dim]

        # --- Classifier ---
        return self.classifier(fused)           # [B,num_classes]


# --------------------------------------------------------------------------
# UJI MILESTONE — forward pass utuh dari dua input sampai 5 logit
# --------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    appearance = torch.randn(2, 6, 224, 224, device=device)
    motion     = torch.randn(2, 3, 224, 224, device=device)

    model = FaceSleuthR(num_classes=5, pretrained=True).to(device)
    logits = model(appearance, motion)

    print(f"[shape] appearance in : {tuple(appearance.shape)}")
    print(f"[shape] motion in     : {tuple(motion.shape)}")
    print(f"[shape] logits out    : {tuple(logits.shape)}  (harusnya [2, 5])")
    assert logits.shape == (2, 5), "Output logits salah!"

    # cek backward jalan untuk seluruh model
    target = torch.tensor([0, 3], device=device)
    loss = nn.functional.cross_entropy(logits, target)
    loss.backward()
    print(f"[loss]  contoh cross-entropy: {loss.item():.4f}")

    # pastikan gradien sampai ke theta SOA (ujung terjauh) — bukti seluruh rantai hidup
    g = model.motion.soa1.theta.grad
    print(f"[grad]  gradien sampai ke theta SOA pertama? {g is not None}")
    assert g is not None, "Gradien tidak sampai ke SOA — rantai putus!"

    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[param] total: {total:,} | trainable: {train:,}")
    print("\n[OK] FaceSleuth-R utuh lulus: dua input -> 5 logit, gradien mengalir penuh.")
