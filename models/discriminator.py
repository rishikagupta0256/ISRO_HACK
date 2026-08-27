import torch
import torch.nn as nn

class PatchGANDiscriminator(nn.Module):
    """Judges realism per local patch rather than the whole image at once —
    input is the IR image and an RGB image CONCATENATED together (conditional
    GAN: the discriminator checks 'does this RGB match THIS specific IR?',
    not just 'does this RGB look real in general')."""
    def __init__(self, in_channels=4):  # 1 (IR) + 3 (RGB) = 4
        super().__init__()
        def block(in_ch, out_ch, normalize=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, 64, normalize=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1)  # outputs a grid of real/fake scores
        )

    def forward(self, ir_img, rgb_img):
        x = torch.cat((ir_img, rgb_img), 1)  # combine along channel dimension
        return self.model(x)