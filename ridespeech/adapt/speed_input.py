"""GTCRN that is told how fast the motorcycle goes."""

import torch
from torch import nn

from ..vendored.gtcrn import GTCRN

SPEEDS = (40, 60, 80)


class SpeedAwareGTCRN(nn.Module):
    """A scale and a shift for every speed, channel and frequency band, at two places.

    One pair sits between the encoder and the first recurrent block, the other between the
    second recurrent block and the decoder: 6,336 parameters, FiLM with a bin axis. They start
    as "change nothing". The attribute names are the tensor names in the weights files.
    """

    def __init__(self, network: GTCRN):
        super().__init__()
        size = (len(SPEEDS), 16, 33)
        self.base = network
        self.scale1, self.shift1, self.scale2, self.shift2 = (
            nn.Parameter(torch.full(size, value)) for value in (1.0, 0.0, 1.0, 0.0)
        )

    def forward(self, spectra: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        """``speed`` holds one index into SPEEDS per signal of the batch."""
        net = self.base
        real, imag = spectra[..., 0].permute(0, 2, 1), spectra[..., 1].permute(0, 2, 1)
        size = torch.sqrt(real**2 + imag**2 + 1e-12)
        x = net.sfe(net.erb.bm(torch.stack([size, real, imag], dim=1)))
        x, skipped = net.encoder(x)
        x = x * self.scale1[speed][:, :, None] + self.shift1[speed][:, :, None]
        x = net.dpgrnn2(net.dpgrnn1(x))
        x = x * self.scale2[speed][:, :, None] + self.shift2[speed][:, :, None]
        mask = net.erb.bs(net.decoder(x, skipped))
        return net.mask(mask, spectra.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
