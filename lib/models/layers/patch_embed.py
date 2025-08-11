import torch.nn as nn
import torch
import math

from timm.models.layers import to_2tuple, trunc_normal_


class Filter(nn.Module):

    def __init__(self, dim, h, w, cut=30, order=2):
        super().__init__()
        self.complex_weight = nn.Parameter(torch.randn(dim, h, w, 2, dtype=torch.float32) * 0.01)
        trunc_normal_(self.complex_weight, std=.02)
        self.cut = cut
        self.order = order

    def forward(self, x):

        B, C, H, W = x.shape

        x = x.to(torch.float32)
        x = torch.fft.rfft2(x, dim=(2, 3), norm='ortho')
        x = torch.fft.fftshift(x)
        B, C, h, w = x.shape

        rows, cols = h, w
        crow, ccol = rows // 2, cols // 2

        mask = torch.ones(1, rows, cols, dtype=torch.float32).cuda()

        for i in range(rows):
            for j in range(cols):
                distance = math.sqrt((i - crow) ** 2 + (j - ccol) ** 2)
                if distance == 0:
                    mask[0, i, j] = 0
                else:
                    mask[0, i, j] = 1 / (1 + (self.cut / distance) ** (2 * self.order))

        mask = torch.cat([mask] * 768, dim=0) * 0.00001

        weight = torch.view_as_complex(self.complex_weight) * 0.00001

        x = x + x * mask + x * weight
        x = torch.fft.ifftshift(x)
        x = torch.fft.irfft2(x, s=(H, W), dim=(2, 3), norm='ortho')

        return x


class PatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None, flatten=True):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

        self.filter1 = Filter(dim=embed_dim, h=24, w=13, cut=10, order=2)
        self.filter2 = Filter(dim=embed_dim, h=12, w=7, cut=5, order=2)

    def forward(self, x):
        # allow different input size
        # B, C, H, W = x.shape
        # _assert(H == self.img_size[0], f"Input image height ({H}) doesn't match model ({self.img_size[0]}).")
        # _assert(W == self.img_size[1], f"Input image width ({W}) doesn't match model ({self.img_size[1]}).")
        x = self.proj(x)
        B, C, H, W = x.shape
        if H == 24:
            x = self.filter1(x)
        else:
            x = self.filter2(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x
