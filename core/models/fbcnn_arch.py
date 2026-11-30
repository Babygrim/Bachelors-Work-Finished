"""FBCNN JPEG artifact removal (Jiang et al., "Towards Flexible Blind JPEG Artifacts Removal", ICCV 2021).

Trimmed port of models/network_fbcnn.py from github.com/jiaxi-jiang/FBCNN (Apache-2.0), keeping only
the strideconv/convtranspose configuration of the released weights. Module names match the original,
so its checkpoints load with strict=True.
"""

import torch
from torch import nn


def _conv_relu_conv(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, 1, 1),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels, channels, 3, 1, 1),
    )


class _ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.res = _conv_relu_conv(channels)

    def forward(self, x):
        return x + self.res(x)


class _QFAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.res = _conv_relu_conv(channels)

    def forward(self, x, gamma, beta):
        return x + gamma[:, :, None, None] * self.res(x) + beta[:, :, None, None]


class FBCNN(nn.Module):
    """Input height and width must be multiples of 8 (three 2x downsamplings).

    `strength` is a (1, 1) tensor holding 1 - QF/100 of the JPEG quality the input should be treated
    as (0 = barely compressed, 1 = heavily compressed). A negative value uses the quality the network
    predicts from the image itself.
    """

    def __init__(self, in_nc=3, out_nc=3, nc=(64, 128, 256, 512), nb=4):
        super().__init__()
        self.nb = nb
        self.m_head = nn.Conv2d(in_nc, nc[0], 3, 1, 1)

        def down(c_in, c_out):
            return nn.Sequential(*[_ResBlock(c_in) for _ in range(nb)], nn.Conv2d(c_in, c_out, 2, 2, 0))

        def up(c_in, c_out):
            return nn.ModuleList([
                nn.ConvTranspose2d(c_in, c_out, 2, 2, 0),
                *[_QFAttention(c_out) for _ in range(nb)],
            ])

        self.m_down1 = down(nc[0], nc[1])
        self.m_down2 = down(nc[1], nc[2])
        self.m_down3 = down(nc[2], nc[3])
        self.m_body_encoder = nn.Sequential(*[_ResBlock(nc[3]) for _ in range(nb)])
        self.m_body_decoder = nn.Sequential(*[_ResBlock(nc[3]) for _ in range(nb)])
        self.m_up3 = up(nc[3], nc[2])
        self.m_up2 = up(nc[2], nc[1])
        self.m_up1 = up(nc[1], nc[0])
        self.m_tail = nn.Conv2d(nc[0], out_nc, 3, 1, 1)

        self.qf_pred = nn.Sequential(
            *[_ResBlock(nc[3]) for _ in range(nb)],
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 1), nn.Sigmoid(),
        )
        self.qf_embed = nn.Sequential(
            nn.Linear(1, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
        )
        for level, channels in ((3, nc[2]), (2, nc[1]), (1, nc[0])):
            setattr(self, f"to_gamma_{level}", nn.Sequential(nn.Linear(512, channels), nn.Sigmoid()))
            setattr(self, f"to_beta_{level}", nn.Sequential(nn.Linear(512, channels), nn.Tanh()))

    def forward(self, x, strength):
        x1 = self.m_head(x)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body_encoder(x4)
        predicted = self.qf_pred(x)
        x = self.m_body_decoder(x)

        strength = strength.to(predicted.dtype)
        embedding = self.qf_embed(torch.where(strength < 0, predicted, strength))

        x = x + x4
        for level, skip in ((3, x3), (2, x2), (1, x1)):
            blocks = getattr(self, f"m_up{level}")
            gamma = getattr(self, f"to_gamma_{level}")(embedding)
            beta = getattr(self, f"to_beta_{level}")(embedding)
            x = blocks[0](x)
            for block in blocks[1:]:
                x = block(x, gamma, beta)
            x = x + skip
        return self.m_tail(x)
