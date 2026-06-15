"""
models/soa.py — Single-Orientation Attention (SOA)

Implementasi versi "rotasi-grid": daripada membuat garis miring, peta fitur
diputar -theta sehingga garis arah jadi lurus, di-pool sepanjang baris, lalu
attention di-broadcast kembali. theta adalah parameter yang DIPELAJARI.

Tiga langkah sesuai paper:
  1. Orientation-Aware Pooling (OAP): rata-rata fitur sepanjang arah theta.
  2. Attention Vector Generation : bottleneck 1x1 conv -> GELU -> 1x1 conv -> sigmoid.
  3. Feature Re-weighting        : kalikan attention kembali ke fitur asli.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SOA(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, init_theta_deg: float = 88.0):
        """
        channels      : jumlah channel peta fitur masuk.
        reduction     : faktor penyempitan bottleneck attention.
        init_theta_deg: inisialisasi sudut (paper menemukan prior ~88 derajat,
                        jadi kita mulai dari sana; tetap akan dipelajari).
        """
        super().__init__()
        # theta sebagai parameter yang dipelajari (disimpan dalam radian).
        init_rad = torch.tensor(init_theta_deg * torch.pi / 180.0, dtype=torch.float32)
        self.theta = nn.Parameter(init_rad)

        hidden = max(1, channels // reduction)
        # Bottleneck attention: Conv1d di sepanjang dimensi panjang (L) hasil pooling.
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.act = nn.GELU()

    def _rotation_grid(self, x, angle):
        """Bangun affine grid untuk memutar x sebesar `angle` (radian)."""
        B = x.size(0)
        cos, sin = torch.cos(angle), torch.sin(angle)
        # matriks rotasi 2x3 untuk affine_grid (theta affine PyTorch)
        mat = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype)
        mat[:, 0, 0], mat[:, 0, 1] = cos, -sin
        mat[:, 1, 0], mat[:, 1, 1] = sin, cos
        grid = F.affine_grid(mat, x.size(), align_corners=False)
        return grid

    def forward(self, x):
        # x: [B, C, H, W]
        B, Cc, H, W = x.shape

        # --- Langkah 1: OAP via rotasi ---
        # Putar -theta supaya arah theta jadi sejajar sumbu (baris lurus).
        grid_fwd = self._rotation_grid(x, -self.theta)
        x_rot = F.grid_sample(x, grid_fwd, align_corners=False, padding_mode="zeros")

        # Pool sepanjang sumbu tinggi (H): rata-rata tiap kolom -> representasi 1D arah.
        # hasil: [B, C, W]  (W berperan sebagai "panjang garis" L)
        pooled = x_rot.mean(dim=2)

        # --- Langkah 2: Attention Vector ---
        a = self.fc2(self.act(self.fc1(pooled)))  # [B, C, W]
        a = torch.sigmoid(a)                       # bobot per-(channel, posisi) [0,1]

        # Kembalikan attention ke bentuk peta 2D: ulang sepanjang H, lalu putar balik.
        attn_rot = a.unsqueeze(2).expand(B, Cc, H, W)        # [B,C,H,W] di ruang terotasi
        grid_bwd = self._rotation_grid(x, self.theta)         # putar balik +theta
        attn = F.grid_sample(attn_rot, grid_bwd, align_corners=False, padding_mode="border")

        # --- Langkah 3: Feature Re-weighting ---
        return x * attn

    def theta_degrees(self):
        """Sudut yang dipelajari saat ini, dalam derajat (untuk inspeksi)."""
        return float(self.theta.detach() * 180.0 / torch.pi)


# --------------------------------------------------------------------------
# UJI MILESTONE: dimensi konsisten, theta bisa di-train, gradien mengalir.
# --------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, Cc, H, W = 2, 64, 28, 28
    x = torch.randn(B, Cc, H, W, requires_grad=True)

    soa = SOA(channels=Cc, init_theta_deg=88.0)
    y = soa(x)

    print(f"[shape] input  : {tuple(x.shape)}")
    print(f"[shape] output : {tuple(y.shape)}  (harus sama dengan input)")
    assert y.shape == x.shape, "Output shape != input shape!"

    print(f"[theta] awal   : {soa.theta_degrees():.2f} derajat")
    print(f"[theta] adalah Parameter (bisa dilatih)? {soa.theta.requires_grad}")

    # cek gradien mengalir ke theta dan ke input
    loss = y.mean()
    loss.backward()
    print(f"[grad]  theta.grad ada?  {soa.theta.grad is not None}")
    print(f"[grad]  input.grad ada?  {x.grad is not None}")
    assert soa.theta.grad is not None, "theta tidak menerima gradien!"

    n_params = sum(p.numel() for p in soa.parameters())
    print(f"[param] jumlah parameter SOA: {n_params}")
    print("\n[OK] SOA lulus: dimensi konsisten, theta trainable, gradien mengalir.")
