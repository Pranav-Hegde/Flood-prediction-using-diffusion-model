import torch
import torch.nn as nn

class ConditionEncoder(nn.Module):
    """Encode rainfall, DEM, and LULC inputs into a feature map.
    The output channel dimension matches ``hidden_dim`` (default 32).
    """

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        # Rainfall encoder (24 timesteps -> 64 channels)
        self.rain_conv = nn.Sequential(
            nn.Conv2d(24, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        # DEM encoder (1 channel -> 64 channels)
        self.dem_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        # LULC encoder (categorical -> embedding -> 64 channels)
        self.lulc_embedding = nn.Embedding(7, 32)  # 6 classes + padding
        self.lulc_conv = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        # Fuse the three 64‑channel streams into ``hidden_dim`` channels
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(64 * 3, hidden_dim, 1),
            nn.ReLU(inplace=True)
        )

    def forward(self, rainfall: torch.Tensor, dem: torch.Tensor, lulc: torch.Tensor) -> torch.Tensor:
        """Forward pass returning a tensor of shape (B, hidden_dim, H, W)."""
        rain_feat = self.rain_conv(rainfall)          # (B, 64, H, W)
        dem_feat = self.dem_conv(dem)                # (B, 64, H, W)
        lulc_emb = self.lulc_embedding(lulc)        # (B, H, W, 32)
        lulc_emb = lulc_emb.permute(0, 3, 1, 2)      # (B, 32, H, W)
        lulc_feat = self.lulc_conv(lulc_emb)        # (B, 64, H, W)
        combined = torch.cat([rain_feat, dem_feat, lulc_feat], dim=1)  # (B, 192, H, W)
        encoded = self.fusion_conv(combined)         # (B, hidden_dim, H, W)
        return encoded