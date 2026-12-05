"""
models.py -- Neural networks shared by BOTH generative methods.

Key design decision: flow matching and DDPM both need a network
    net(x, t) -> tensor with the same shape as x,
where t in [0,1] is a (per-sample) time. For flow matching the output is a
velocity; for DDPM it is a noise prediction. Because the signature is
identical, one backbone serves both methods -- this is what makes our
comparison fair (same architecture, same parameter count).

Two backbones:
  * MLP  -- for 2D data (and flattened MNIST). Time is embedded with the
            sinusoidal features used in transformers/diffusion papers and
            concatenated to the input.
  * UNet -- small convolutional U-Net for 28x28 images. Time embedding is
            added to feature maps inside each block.
"""

import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Map scalar t to a vector [sin(w_1 t), cos(w_1 t), ..., sin(w_k t), cos(w_k t)].

    Why not just feed t as one number? A single scalar gives the network a
    very "low-resolution" view of time; sinusoidal features at multiple
    frequencies let it easily represent functions that change quickly in t.
    Same trick as positional encoding in transformers.
    """

    def __init__(self, dim):
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError("time embedding dimension must be even and >= 4")
        self.dim = dim

    def forward(self, t):
        # t: (B,) in [0,1]
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * (-math.log(10000.0) / (half - 1))
        )
        args = t[:, None].float() * freqs[None, :] * 1000.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class MLP(nn.Module):
    """Time-conditioned MLP: input (x, time-embedding) -> output same dim as x."""

    def __init__(self, data_dim=2, hidden=128, depth=3, time_dim=32):
        super().__init__()
        self.data_dim = data_dim
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        layers = [nn.Linear(data_dim + time_dim, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, data_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        # x: (B, D) or (B, 1, 28, 28) -- images are flattened transparently
        shape = x.shape
        x = x.reshape(shape[0], -1)
        te = self.time_embed(t)
        out = self.net(torch.cat([x, te], dim=-1))
        return out.reshape(shape)


# ----------------------------------------------------------------------------
# Small U-Net for 28x28 images
# ----------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Two 3x3 convs with GroupNorm and SiLU; time embedding added between them."""

    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.act = nn.SiLU()

    def forward(self, x, temb):
        h = self.act(self.norm1(self.conv1(x)))
        # add time info as a per-channel bias -- standard DDPM conditioning
        h = h + self.time_proj(temb)[:, :, None, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h


class UNet(nn.Module):
    """U-Net: encoder downsamples 28->14->7, decoder mirrors it with skip
    connections. Skips let the net copy fine spatial detail from encoder to
    decoder, so capacity is spent on the *change* the model must predict.
    """

    def __init__(self, base_ch=32, time_dim=64):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
        )
        c = base_ch
        self.enc1 = ConvBlock(1, c, time_dim)          # 28x28
        self.enc2 = ConvBlock(c, 2 * c, time_dim)      # 14x14
        self.mid = ConvBlock(2 * c, 2 * c, time_dim)   # 7x7
        self.dec2 = ConvBlock(4 * c, c, time_dim)      # 14x14 (cat skip)
        self.dec1 = ConvBlock(2 * c, c, time_dim)      # 28x28 (cat skip)
        self.out = nn.Conv2d(c, 1, 1)
        self.down = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x, t):
        temb = self.time_embed(t)
        h1 = self.enc1(x, temb)                        # (B, c, 28, 28)
        h2 = self.enc2(self.down(h1), temb)            # (B, 2c, 14, 14)
        m = self.mid(self.down(h2), temb)              # (B, 2c, 7, 7)
        d2 = self.dec2(torch.cat([self.up(m), h2], 1), temb)   # (B, c, 14, 14)
        d1 = self.dec1(torch.cat([self.up(d2), h1], 1), temb)  # (B, c, 28, 28)
        return self.out(d1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # shape self-check
    for net, x in [(MLP(2, 128, 3), torch.randn(5, 2)),
                   (MLP(784, 512, 3), torch.randn(5, 1, 28, 28)),
                   (UNet(32), torch.randn(5, 1, 28, 28))]:
        t = torch.rand(5)
        y = net(x, t)
        assert y.shape == x.shape, (y.shape, x.shape)
        print(f"{net.__class__.__name__}: in {tuple(x.shape)} -> out {tuple(y.shape)}, "
              f"{count_params(net):,} params")
    print("all shape checks passed")
