import torch
import torch.nn as nn

class UNetDown(nn.Module):
    """One encoder block: Conv -> (optional) BatchNorm -> LeakyReLU.
    Each block halves the spatial size and increases channel depth,
    progressively compressing the image into a compact representation."""
    def __init__(self, in_ch, out_ch, normalize=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class UNetUp(nn.Module):
    """One decoder block: TransposeConv -> BatchNorm -> ReLU.
    Each block doubles spatial size back up, reversing the encoder."""
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip_input):
        x = self.model(x)
        # Concatenate the matching encoder layer's output ("skip connection") —
        # this is what lets fine spatial detail bypass the compressed bottleneck.
        return torch.cat((x, skip_input), 1)

class GeneratorUNet(nn.Module):
    """Full U-Net generator: encoder (down1-down7) compresses,
    decoder (up1-up7) expands back up with skip connections, final layer
    produces a 3-channel RGB image scaled to [-1, 1] via Tanh."""
    def __init__(self, in_channels=1, out_channels=3):
        super().__init__()
        self.down1 = UNetDown(in_channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512)
        self.down5 = UNetDown(512, 512)
        self.down6 = UNetDown(512, 512)
        self.down7 = UNetDown(512, 512, normalize=False)

        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 256)
        self.up5 = UNetUp(512, 128)
        self.up6 = UNetUp(256, 64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x); d2 = self.down2(d1); d3 = self.down3(d2)
        d4 = self.down4(d3); d5 = self.down5(d4); d6 = self.down6(d5)
        d7 = self.down7(d6)

        u1 = self.up1(d7, d6); u2 = self.up2(u1, d5); u3 = self.up3(u2, d4)
        u4 = self.up4(u3, d3); u5 = self.up5(u4, d2); u6 = self.up6(u5, d1)
        return self.final(u6)