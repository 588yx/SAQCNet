import torch
import torch.nn as nn
import torch.nn.functional as F


class AnchorAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., anchor_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.anchor_ratio = anchor_ratio

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # 局部空间信息编码 (DWConv) [cite: 149]
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        # 备份用于残差或空间编码
        identity = x

        # 展平并重排为多头结构 [cite: 145]
        x_flat = x.flatten(2).transpose(1, 2)  # B, N, C
        qkv = self.qkv(x_flat).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # 标准缩放点积注意力 [cite: 146]

        # 生成中心锚点掩码 M [cite: 147, 148]
        mask = torch.full((H, W), float('-inf'), device=x.device)
        hh, ww = int(H * self.anchor_ratio), int(W * self.anchor_ratio)
        top, left = (H - hh) // 2, (W - ww) // 2
        mask[top:top + hh, left:left + ww] = 0.0
        mask = mask.flatten().unsqueeze(0).unsqueeze(0)  # 1, 1, N

        attn = attn + mask  # 引入锚点约束 [cite: 148]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # 恢复空间结构并融合位置编码 [cite: 149]
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = x + self.dwconv(identity)
        return x