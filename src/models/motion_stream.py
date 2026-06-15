"""
models/motion_stream.py — FASE 4b

Motion Stream FaceSleuth-R:
  ResNet-18 (pretrained ImageNet) sebagai backbone, dengan SATU modul SOA
  disisipkan setelah TIAP tahap (layer1..layer4). Jadi 4 SOA multi-scale,
  masing-masing belajar orientasi theta-nya sendiri (sesuai gambar paper).

Channel per tahap ResNet-18: layer1=64, layer2=128, layer3=256, layer4=512.

Input : [B, 3, 224, 224]  (flow-x, flow-y, magnitude)
Output : feature map [B, 512, 7, 7]
"""
import sys
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
from soa import SOA  # kalau kamu menaruh soa.py di models/, ganti ke: from models.soa import SOA


class MotionStream(nn.Module):
    def __init__(self, pretrained: bool = True, init_theta_deg: float = 88.0):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        # Stem (conv1 -> bn -> relu -> maxpool)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)

        # 4 tahap residual
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4

        # 4 modul SOA, satu per tahap, channel mengikuti output tahap masing-masing
        self.soa1 = SOA(64,  init_theta_deg=init_theta_deg)
        self.soa2 = SOA(128, init_theta_deg=init_theta_deg)
        self.soa3 = SOA(256, init_theta_deg=init_theta_deg)
        self.soa4 = SOA(512, init_theta_deg=init_theta_deg)

        self.out_channels = 512

    def forward(self, x):
        x = self.stem(x)              # [B,64,56,56]
        x = self.soa1(self.layer1(x)) # [B,64,56,56]
        x = self.soa2(self.layer2(x)) # [B,128,28,28]
        x = self.soa3(self.layer3(x)) # [B,256,14,14]
        x = self.soa4(self.layer4(x)) # [B,512,7,7]
        return x

    def thetas(self):
        """Sudut yang dipelajari tiap SOA (derajat) — untuk inspeksi di Fase 6."""
        return {
            "soa1": self.soa1.theta_degrees(),
            "soa2": self.soa2.theta_degrees(),
            "soa3": self.soa3.theta_degrees(),
            "soa4": self.soa4.theta_degrees(),
        }


# --------------------------------------------------------------------------
# UJI MILESTONE
# --------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224, requires_grad=True)

    net = MotionStream(pretrained=True)
    y = net(x)

    print(f"[shape] input  : {tuple(x.shape)}")
    print(f"[shape] output : {tuple(y.shape)}  (harusnya [2, 512, 7, 7])")
    assert y.shape == (2, 512, 7, 7), "Output shape salah!"

    print(f"[soa]   theta tiap modul (derajat): {net.thetas()}")

    # cek gradien mengalir ke semua theta SOA
    loss = y.mean()
    loss.backward()
    grads_ok = all(getattr(net, f"soa{i}").theta.grad is not None for i in range(1, 5))
    print(f"[grad]  gradien mengalir ke semua 4 theta SOA? {grads_ok}")
    assert grads_ok, "Ada theta SOA yang tidak menerima gradien!"

    n_params = sum(p.numel() for p in net.parameters())
    print(f"[param] total parameter motion stream: {n_params:,}")
    print("\n[OK] Motion stream lulus: 4 SOA multi-scale aktif, gradien mengalir.")
