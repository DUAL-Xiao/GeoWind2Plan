"""Neural network for one patch, built from Fourier layers and gated MLPs.

A per-cell MLP first lifts the inputs to `width` channels. Each of the `layers` blocks then adds two terms to its
input. One is a 1x1x1 convolution. The other passes through instance norm, a spectral convolution, instance norm
again and a gated MLP. GELU follows every block except the last. A final per-cell MLP gives the outputs."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv3d(nn.Module):
    """Spectral convolution: the lowest Fourier modes are multiplied by learned complex weights."""

    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.out_channels = out_channels
        self.modes = (modes1, modes2, modes3)
        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2, modes3)
        self.weights1 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))

    @staticmethod
    def multiply(inputs, weights):
        return torch.einsum("bixyz,ioxyz->boxyz", inputs, weights)

    def forward(self, x):
        m1, m2, m3 = self.modes
        # Rare possible bug: cuFFT 10.3.0 (CUDA 11.1) up to its resolution in CUDA 11.4 Update 2 may give wrong 3-D FFT
        # results on sm70 or later GPUs when batch > 1, the total transform size is greater than 4.5 MB and the size of
        # every dimension is in {2, 4, 8, 16, 32, 64, 128, 3, 9, 81, 243, 729, 2187, 6561, 5, 25, 125, 625, 3125, 6,
        # 36, 216, 1296, 7776, 7, 49, 343, 2401, 11, 121} (e.g. patch size 32 or 64); see the cuFFT section of the
        # CUDA 11.4 Update 2 release notes.
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
        out_ft = torch.zeros(x.shape[0], self.out_channels, x.size(-3), x.size(-2), x.size(-1) // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m1, :m2, :m3] = self.multiply(x_ft[:, :, :m1, :m2, :m3], self.weights1)
        out_ft[:, :, -m1:, :m2, :m3] = self.multiply(x_ft[:, :, -m1:, :m2, :m3], self.weights2)
        out_ft[:, :, :m1, -m2:, :m3] = self.multiply(x_ft[:, :, :m1, -m2:, :m3], self.weights3)
        out_ft[:, :, -m1:, -m2:, :m3] = self.multiply(x_ft[:, :, -m1:, -m2:, :m3], self.weights4)
        return torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))


class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super().__init__()
        self.mlp1 = nn.Conv3d(in_channels, mid_channels, 1)
        self.mlp2 = nn.Conv3d(mid_channels, out_channels, 1)

    def forward(self, x):
        return self.mlp2(F.gelu(self.mlp1(x)))


class GatedMLP(nn.Module):
    """Per-cell MLP with a sigmoid gate."""

    def __init__(self, in_channels, out_channels, mid_channels):
        super().__init__()
        self.mlp1 = nn.Conv3d(in_channels, 2 * mid_channels, 1)
        self.mlp2 = nn.Conv3d(mid_channels, out_channels, 1)

    def forward(self, x):
        value, gate = torch.chunk(self.mlp1(x), 2, dim=1)
        return self.mlp2(F.gelu(value * torch.sigmoid(gate)))


class FNO3d(nn.Module):
    def __init__(self, modes, width, input_size, output_size, layers):
        super().__init__()
        self.layers = layers
        self.p = MLP(input_size, width, 2 * width)
        self.conv_layers = nn.ModuleList(SpectralConv3d(width, width, modes, modes, modes) for _ in range(layers))
        self.mlp_layers = nn.ModuleList(GatedMLP(width, width, 2 * width) for _ in range(layers))
        self.w_layers = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
        self.q = MLP(width, output_size, 2 * width)
        self.norm = nn.InstanceNorm3d(width)

    def forward(self, x):
        x = self.p(x)
        for i in range(self.layers):
            spectral = self.mlp_layers[i](self.norm(self.conv_layers[i](self.norm(x))))
            x = spectral + self.w_layers[i](x) + x
            if i < self.layers - 1:
                x = F.gelu(x)
        return self.q(x)


def build_model(config):
    return FNO3d(config["modes"], config["width"], config["input_size"], config["output_size"], config["layers"])
