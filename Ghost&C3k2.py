class GhostConv(nn.Module):
    # 简化版 GhostConv [cite: 137, 138]
    def __init__(self, in_chs, out_chs, kernel_size=1, ratio=2, dw_size=3, stride=1, act=True):
        super(GhostConv, self).__init__()
        self.out_chs = out_chs
        init_chs = out_chs // ratio
        new_chs = init_chs * (ratio - 1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_chs, init_chs, kernel_size, stride, kernel_size//2, bias=False),
            nn.BatchNorm2d(init_chs),
            nn.ReLU(inplace=True) if act else nn.Identity(),
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_chs, new_chs, dw_size, 1, dw_size//2, groups=init_chs, bias=False),
            nn.BatchNorm2d(new_chs),
            nn.ReLU(inplace=True) if act else nn.Identity(),
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.out_chs, :, :]

# C3k2 模块实现建议参考 YOLO11 的结构，结合本文的 GhostConv 替代标准卷积 [cite: 139, 140]。