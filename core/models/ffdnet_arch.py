"""FFDNet colour denoiser (Zhang et al., "FFDNet: Toward a Fast and Flexible Solution for CNN
based Image Denoising", IEEE TIP 2018).

Layer layout of `ffdnet_color.pth` from the KAIR v1.0 release (github.com/cszn/KAIR, MIT): the
image is folded into four half-resolution sub-images, a constant noise-level map is appended and
12 plain 3x3 convolutions predict the clean sub-images. One network covers noise std 0-75.
"""

import torch
from torch import nn
from torch.nn import functional


class FFDNet(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nc=96, nb=12):
        super().__init__()
        layers = [nn.Conv2d(in_nc * 4 + 1, nc, 3, 1, 1), nn.ReLU(inplace=True)]
        for _ in range(nb - 2):
            layers += [nn.Conv2d(nc, nc, 3, 1, 1), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(nc, out_nc * 4, 3, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x, sigma):
        """`x`: RGB in 0..1 with even height and width; `sigma`: (1, 1) noise std / 255."""
        x = functional.pixel_unshuffle(x, 2)
        level = sigma.to(x.dtype).reshape(1, 1, 1, 1).expand(x.shape[0], 1, x.shape[2], x.shape[3])
        return functional.pixel_shuffle(self.model(torch.cat((x, level), 1)), 2)
