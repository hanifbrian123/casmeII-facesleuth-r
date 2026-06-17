"""
models/appearance_stream.py — FASE 4c

Appearance Stream FaceSleuth-R (modul FPF / Facial Position Focalizer):
  Menerima onset+apex yang digabung per-channel (6 channel), melewatkannya
  ke blok Swin Transformer (pretrained ImageNet, diadaptasi ke 6 channel oleh
  timm), untuk menangkap konteks spasial 'di mana' gerakan terjadi (area AU).

Input : [B, 6, 224, 224]
Output : feature vector [B, num_features]   (swin_tiny -> 768)
"""
import torch
import torch.nn as nn
import timm


class AppearanceStream(nn.Module):
    def __init__(self, model_name: str = "swin_tiny_patch4_window7_224",
                 pretrained: bool = True, in_chans: int = 6):
        super().__init__()
        # num_classes=0 -> timm mengembalikan fitur ter-pool (bukan logits klasifikasi).
        # in_chans=6   -> timm mengadaptasi bobot patch-embed pretrained ke 6 channel.
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, in_chans=in_chans, num_classes=0,
        )
        self.num_features = self.backbone.num_features  # swin_tiny -> 768

    def forward(self, x):
        # x: [B, 6, 224, 224] -> [B, num_features]
        return self.backbone(x)


# --------------------------------------------------------------------------
# UJI MILESTONE
# --------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 6, 224, 224, requires_grad=True)

    net = AppearanceStream(pretrained=True)
    y = net(x)

    print(f"[shape] input  : {tuple(x.shape)}")
    print(f"[shape] output : {tuple(y.shape)}  (harusnya [2, {net.num_features}])")
    assert y.shape == (2, net.num_features), "Output shape salah!"

    # cek gradien mengalir balik ke input (jaringan bisa dilatih)
    loss = y.mean()
    loss.backward()
    print(f"[grad]  input.grad ada? {x.grad is not None}")
    assert x.grad is not None, "Gradien tidak mengalir!"

    n_params = sum(p.numel() for p in net.parameters())
    print(f"[param] total parameter appearance stream: {n_params:,}")
    print(f"[info]  num_features (dimensi output): {net.num_features}")
    print("\n[OK] Appearance stream lulus: 6-channel diterima, fitur keluar, gradien mengalir.")
