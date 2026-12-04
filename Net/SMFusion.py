import torch.fft
from thop import profile, clever_format
from Utilities.CUDA_Check import GPUorCPU
DEVICE = GPUorCPU.DEVICE
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from Net.MEF import MEF
from einops import rearrange
import numbers
from GMSA.grassmann import FRMap, QRComposition, Projmap, Orthmap,Orthmap2,  ProjPoolLayer
from GMSA.GSMA import E2R,E2R2 ,AttentionManifold

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

class PatchFlattener1(nn.Module):
    def __init__(self, patch_size):
        super(PatchFlattener1, self).__init__()
        self.patch_size = patch_size

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        assert height % self.patch_size == 0 and width % self.patch_size == 0, "Invalid patch size"
        num_patches = (height // self.patch_size) * (width // self.patch_size)
        patch_height = height // self.patch_size
        patch_width = width // self.patch_size
        # Rearrange patches into columns
        x = x.view(batch_size, channels, patch_height, self.patch_size, patch_width, self.patch_size)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(batch_size, num_patches, -1)
        return x

class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super(ConvLayer, self).__init__()
        reflection_padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.dropout = nn.Dropout2d(p=0.5)
        self.is_last = is_last

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        if self.is_last is False:
            # out = F.normalize(out)
            out = F.relu(out, inplace=True)
            # out = self.dropout(out)
        return out

class AttentionChannel(nn.Module):
    def __init__(self, dim, num_heads, bias, frnum):
        super(AttentionChannel, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.project_out2 = nn.Conv2d(dim, 16, kernel_size=1, bias=bias)

        self.frnum = frnum+1

        self.orthmap = Orthmap(6)

        self.frmap = FRMap(6, self.frnum)

        self.frmap1 = FRMap(6, 5)
        self.frmap2 = FRMap(6, 4)
        self.frmap3 = FRMap(6, 3)
        self.frmap4 = FRMap(6, 2)

        self.reorth = QRComposition()
        self.projmap = Projmap()
        self.projpooling = ProjPoolLayer()

        self.E2R = E2R(1)
        self.E2R2 = E2R2(3)
        self.att1 = AttentionManifold(48, 4)

        in_size=8
        out_size=4
        self.q_trans = FRMap(in_size, out_size)
        self.k_trans = FRMap(in_size, out_size)
        self.v_trans = FRMap(in_size, out_size)


        self.qr = QRComposition()
        self.proj = Projmap()

        self.E2R = E2R(1)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = q.double()
        k = k.double()
        v = v.double()



        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)


        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)


        attn = self.E2R(attn)
        attn = self.orthmap(attn)


        attn = attn.permute(0,1,3,2)
        attn = attn.to("cuda")

        attn1 = self.frmap1(attn)
        attn1 = attn1.permute(0, 1, 3, 2)
        # attn1 = self.qr(attn1)
        attn1 = self.proj(attn1)

        attn2 = self.frmap2(attn)
        attn2 = attn2.permute(0, 1, 3, 2)
        # attn2 = self.qr(attn2)
        attn2 = self.proj(attn2)

        attn3 = self.frmap3(attn)
        attn3 = attn3.permute(0, 1, 3, 2)
        # attn3 = self.qr(attn3)
        attn3 = self.proj(attn3)

        attn4 = self.frmap4(attn)
        attn4 = attn4.permute(0, 1, 3, 2)
        # attn4 = self.qr(attn4)
        attn4 = self.proj(attn4)



        attn = self.frmap(attn)
        attn = attn.permute(0, 1, 3, 2)
        # attn = self.qr(attn)
        attn = self.proj(attn)

        out1 = (attn1 @ v)
        out2 = (attn2 @ v)
        out3 = (attn3 @ v)
        out4 = (attn4 @ v)


        out = out1+out2+out3+out4
        out = out / 4

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = out.float()
        out = self.project_out(out)

        return out

class AttentionSpatial(nn.Module):
    def __init__(self, dim, num_heads, bias, frnum):
        super(AttentionSpatial, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.project_out2 = nn.Conv2d(dim, 16, kernel_size=1, bias=bias)

        self.frnum = frnum+1

        self.orthmap = Orthmap2(15)
        self.frmap = FRMap(15, 15)
        self.reorth = QRComposition()
        self.projmap = Projmap()
        self.projpooling = ProjPoolLayer()

        self.att1 = AttentionManifold(48, 4)

        in_size = 8
        out_size = 4
        self.q_trans = FRMap(in_size, out_size)
        self.k_trans = FRMap(in_size, out_size)
        self.v_trans = FRMap(in_size, out_size)

        self.qr = QRComposition()
        self.proj = Projmap()

        self.E2R = E2R(1)
        self.E2R2 = E2R2(1)

        self.patch = PatchFlattener1(16)          # 将特征图分割成 16x16 的不重叠块
        self.conv64to1 = ConvLayer(64, 1, 1, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        patch_size = self.patch.patch_size        # 16

        # ----- 自动 padding 到能被 patch_size 整除的尺寸 -----
        pad_h = (patch_size - h % patch_size) % patch_size
        pad_w = (patch_size - w % patch_size) % patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))   # 右、下 padding
            _, _, h_pad, w_pad = x.shape
        else:
            h_pad, w_pad = h, w

        num_patches_h = h_pad // patch_size
        num_patches_w = w_pad // patch_size
        num_patches = num_patches_h * num_patches_w

        # ---------- 生成 q, k, v ----------
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # 对每个通道独立进行 patch 分割
        processed_channels1 = []
        processed_channels2 = []
        processed_channels3 = []
        for i in range(c):
            channel1 = q[:, i, :, :].unsqueeze(1)
            processed_channel1 = self.patch(channel1)          # (b, 1, num_patches, patch_dim)
            processed_channels1.append(processed_channel1.unsqueeze(1))

            channel2 = k[:, i, :, :].unsqueeze(1)
            processed_channel2 = self.patch(channel2)
            processed_channels2.append(processed_channel2.unsqueeze(1))

            channel3 = v[:, i, :, :].unsqueeze(1)
            processed_channel3 = self.patch(channel3)
            processed_channels3.append(processed_channel3.unsqueeze(1))

        q = torch.cat(processed_channels1, dim=1)   # (b, c, num_patches, patch_dim)
        k = torch.cat(processed_channels2, dim=1)
        v = torch.cat(processed_channels3, dim=1)

        # 重塑为多头形式
        q = rearrange(q, 'b (head c) n p -> b head c n p',
                      head=self.num_heads)          # (b, head, c, num_patches, patch_dim)
        k = rearrange(k, 'b (head c) n p -> b head c n p',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) n p -> b head c n p',
                      head=self.num_heads)

        q = q.double()
        k = k.double()
        v = v.double()

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # ---------- 注意力计算 ----------
        attn = (q @ k.transpose(-2, -1)) * self.temperature   # (b, head, c, n, n)
        attn = attn.softmax(dim=-1)

        # ---------- 流形变换（保持不变） ----------
        attn = self.E2R2(attn)
        attn = self.orthmap(attn)
        attn = attn.permute(0, 1, 2, 4, 3)
        attn = attn.to("cuda")
        attn = self.frmap(attn)
        attn = attn.permute(0, 1, 2, 4, 3)
        attn = self.proj(attn)

        # 加权聚合得到输出
        out = attn @ v          # (b, head, c, num_patches, patch_dim)

        # ========== 将 patch 表示还原为图像（padded 尺寸）==========
        out = out.view(b, self.num_heads, c // self.num_heads,
                       num_patches_h, num_patches_w,
                       patch_size, patch_size)          # (b, head, c, ph, pw, ps, ps)

        out = rearrange(out, 'b head c ph pw ps1 ps2 -> b (head c) (ph ps1) (pw ps2)')


        out = out.float()
        out = self.project_out(out)


        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]

        return out

class AttentionCrossChannel(nn.Module):
    def __init__(self, dim, num_heads, bias, frnum):
        super(AttentionCrossChannel, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.frnum = frnum+1

        self.orthmap = Orthmap(6)

        self.frmap = FRMap(6, self.frnum)

        self.frmap1 = FRMap(6, 5)
        self.frmap2 = FRMap(6, 4)
        self.frmap3 = FRMap(6, 3)
        self.frmap4 = FRMap(6, 2)
        self.reorth = QRComposition()
        self.projmap = Projmap()
        self.projpooling = ProjPoolLayer()

        self.E2R = E2R(1)
        self.E2R2 = E2R2(3)
        self.att1 = AttentionManifold(48, 4)

        in_size=8
        out_size=4
        self.q_trans = FRMap(in_size, out_size)
        self.k_trans = FRMap(in_size, out_size)
        self.v_trans = FRMap(in_size, out_size)


        self.qr = QRComposition()
        self.proj = Projmap()

        self.E2R = E2R(1)

    def forward(self, xir,xvi):
        b, c, h, w = xir.shape


        qkv1 = self.qkv_dwconv(self.qkv(xir))
        qkv2 = self.qkv_dwconv(self.qkv(xvi))

        q1, k1, v1 = qkv1.chunk(3, dim=1)
        q2, k2, v2 = qkv2.chunk(3, dim=1)

        q1 = rearrange(q1, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k1 = rearrange(k1, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v1 = rearrange(v1, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q2 = rearrange(q2, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k2 = rearrange(k2, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v2 = rearrange(v2, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q1 = q1.double()
        k1 = k1.double()
        v1 = v1.double()

        q2 = q2.double()
        k2 = k2.double()
        v2 = v2.double()

        q1 = torch.nn.functional.normalize(q1, dim=-1)
        k1 = torch.nn.functional.normalize(k1, dim=-1)

        q2 = torch.nn.functional.normalize(q2, dim=-1)
        k2 = torch.nn.functional.normalize(k2, dim=-1)

        attn1 = (q1 @ k2.transpose(-2, -1)) * self.temperature
        attn1 = attn1.softmax(dim=-1)

        attn1 = self.E2R(attn1)
        if attn1.ndim == 5:
            attn1 = attn1.squeeze(0)

        attn1 = self.orthmap(attn1)
        attn1 = attn1.permute(0,1,3,2)
        attn1 = attn1.to("cuda")

        attn11 = self.frmap1(attn1)
        attn11 = attn11.permute(0, 1, 3, 2)
        attn11 = self.proj(attn11)

        attn12 = self.frmap2(attn1)
        attn12 = attn12.permute(0, 1, 3, 2)
        attn12 = self.proj(attn12)

        attn13 = self.frmap3(attn1)
        attn13 = attn13.permute(0, 1, 3, 2)
        attn13 = self.proj(attn13)

        attn14 = self.frmap4(attn1)
        attn14 = attn14.permute(0, 1, 3, 2)
        attn14 = self.proj(attn14)

        attn2 = (q2 @ k1.transpose(-2, -1)) * self.temperature
        attn2 = attn2.softmax(dim=-1)
        attn2 = self.E2R(attn2)
        if attn2.ndim == 5:
            attn2 = attn2.squeeze(0)

        attn2 = self.orthmap(attn2)
        attn2 = attn2.permute(0, 1, 3, 2)
        attn2 = attn2.to("cuda")

        attn21 = self.frmap1(attn2)
        attn21 = attn21.permute(0, 1, 3, 2)
        attn21 = self.proj(attn21)

        attn22 = self.frmap2(attn2)
        attn22 = attn22.permute(0, 1, 3, 2)
        attn22 = self.proj(attn22)

        attn23 = self.frmap3(attn2)
        attn23 = attn23.permute(0, 1, 3, 2)
        attn23 = self.proj(attn23)

        attn24 = self.frmap4(attn2)
        attn24 = attn24.permute(0, 1, 3, 2)
        attn24 = self.proj(attn24)


        out1 = (attn1 @ v1)

        out11 = (attn11 @ v1)
        out12 = (attn12 @ v1)
        out13 = (attn13 @ v1)
        out14 = (attn14 @ v1)
        out1 = out11+out12+out13+out14
        out1 = out1 / 4


        out1 = rearrange(out1, 'b head c (h w) -> b (head c) h w',
                         head=self.num_heads, h=h, w=w)




        out21 = (attn21 @ v2)
        out22 = (attn22 @ v2)
        out23 = (attn23 @ v2)
        out24 = (attn24 @ v2)
        out2 = out21 + out22 + out23 + out24
        out2 = out2 / 4
        # out2 = (attn2 @ v2)
        out2 = rearrange(out2, 'b head c (h w) -> b (head c) h w',
                         head=self.num_heads, h=h, w=w)

        out1 = out1.float()
        out1 = self.project_out(out1)

        out2 = out2.float()
        out2 = self.project_out(out2)


        return [out1,out2]

class AttentionCrossSpatial(nn.Module):
    def __init__(self, dim, num_heads, bias, frnum):
        super(AttentionCrossSpatial, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.frnum = frnum+1

        self.orthmap = Orthmap2(15)
        self.frmap = FRMap(15 ,15)
        self.reorth = QRComposition()
        self.projmap = Projmap()
        self.projpooling = ProjPoolLayer()

        self.att1 = AttentionManifold(48, 4)

        in_size=8
        out_size=4
        self.q_trans = FRMap(in_size, out_size)
        self.k_trans = FRMap(in_size, out_size)
        self.v_trans = FRMap(in_size, out_size)

        self.qr = QRComposition()
        self.proj = Projmap()

        self.E2R = E2R(1)
        self.E2R2 = E2R2(1)

        self.patch = PatchFlattener1(16)          # patch_size = 16
        self.conv64to1 = ConvLayer(64, 1, 1, 1)

    def forward(self, xir, xvi):
        b, c, h, w = xir.shape
        patch_size = self.patch.patch_size        # 16

        # ----- 自动 padding 到能被 patch_size 整除的尺寸 -----
        pad_h = (patch_size - h % patch_size) % patch_size
        pad_w = (patch_size - w % patch_size) % patch_size
        if pad_h > 0 or pad_w > 0:
            xir = F.pad(xir, (0, pad_w, 0, pad_h))
            xvi = F.pad(xvi, (0, pad_w, 0, pad_h))
            _, _, h_pad, w_pad = xir.shape
        else:
            h_pad, w_pad = h, w

        num_patches_h = h_pad // patch_size
        num_patches_w = w_pad // patch_size
        num_patches = num_patches_h * num_patches_w

        # ---------- 生成 q, k, v ----------
        qkv1 = self.qkv_dwconv(self.qkv(xir))
        qkv2 = self.qkv_dwconv(self.qkv(xvi))
        q1, k1, v1 = qkv1.chunk(3, dim=1)
        q2, k2, v2 = qkv2.chunk(3, dim=1)

        # ---------- 对每个通道独立进行 patch 分割 ----------
        def patchify(tensor):
            # tensor: (b, c, h_pad, w_pad) -> (b, c, num_patches, patch_dim)
            channels = []
            for i in range(c):
                ch = tensor[:, i:i+1, :, :]          # (b, 1, h_pad, w_pad)
                patched = self.patch(ch)             # (b, num_patches, patch_dim)
                channels.append(patched.unsqueeze(1)) # (b, 1, num_patches, patch_dim)
            return torch.cat(channels, dim=1)         # (b, c, num_patches, patch_dim)


        q1 = patchify(q1)
        k1 = patchify(k1)
        v1 = patchify(v1)
        q2 = patchify(q2)
        k2 = patchify(k2)
        v2 = patchify(v2)

        # ---------- 重塑为多头形式 ----------
        # 确保 c 能被 num_heads 整除
        assert c % self.num_heads == 0, f"dim {c} must be divisible by num_heads {self.num_heads}"
        d = c // self.num_heads  # 每个头的通道数

        q1 = rearrange(q1, 'b (h d) n p -> b h d n p', h=self.num_heads)
        k1 = rearrange(k1, 'b (h d) n p -> b h d n p', h=self.num_heads)
        v1 = rearrange(v1, 'b (h d) n p -> b h d n p', h=self.num_heads)
        q2 = rearrange(q2, 'b (h d) n p -> b h d n p', h=self.num_heads)
        k2 = rearrange(k2, 'b (h d) n p -> b h d n p', h=self.num_heads)
        v2 = rearrange(v2, 'b (h d) n p -> b h d n p', h=self.num_heads)

        q1 = q1.double()
        k1 = k1.double()
        v1 = v1.double()
        q2 = q2.double()
        k2 = k2.double()
        v2 = v2.double()

        # 在 patch 维度上归一化
        q1 = F.normalize(q1, dim=-1)
        k1 = F.normalize(k1, dim=-1)
        q2 = F.normalize(q2, dim=-1)
        k2 = F.normalize(k2, dim=-1)

        # ---------- 交叉注意力计算 ----------
        attn1 = (q1 @ k2.transpose(-2, -1)) * self.temperature.view(1, self.num_heads, 1, 1, 1)   # (b, h, d, n, n)
        attn1 = attn1.softmax(dim=-1)


        attn2 = (q2 @ k1.transpose(-2, -1)) * self.temperature.view(1, self.num_heads, 1, 1, 1)
        attn2 = attn2.softmax(dim=-1)

        # ---------- 流形变换 (与 AttentionSpatial 一致) ----------
        def manifold_transform(attn):
            attn = self.E2R2(attn)
            attn = self.orthmap(attn)
            attn = attn.permute(0, 1, 2, 4, 3)      # 转置最后两维
            attn = attn.to("cuda")
            attn = self.frmap(attn)
            attn = attn.permute(0, 1, 2, 4, 3)      # 转置回来
            attn = self.proj(attn)
            return attn

        attn1 = manifold_transform(attn1)
        attn2 = manifold_transform(attn2)

        # ---------- 加权聚合 ----------
        out1 = attn1 @ v1   # (b, h, d, n, patch_dim)
        out2 = attn2 @ v2

        # ---------- 还原为图像 (padded 尺寸) ----------
        out1 = rearrange(out1, 'b h d (nh nw) (ps1 ps2) -> b (h d) (nh ps1) (nw ps2)',
                         nh=num_patches_h, nw=num_patches_w,
                         ps1=patch_size, ps2=patch_size)
        out2 = rearrange(out2, 'b h d (nh nw) (ps1 ps2) -> b (h d) (nh ps1) (nw ps2)',
                         nh=num_patches_h, nw=num_patches_w,
                         ps1=patch_size, ps2=patch_size)

        out1 = out1.float()
        out2 = out2.float()

        out1 = self.project_out(out1)   # 调整通道 (h*d == dim)
        out2 = self.project_out(out2)

        # ----- 裁剪回原始尺寸 -----
        if pad_h > 0 or pad_w > 0:
            out1 = out1[:, :, :h, :w]
            out2 = out2[:, :, :h, :w]

        return [out1, out2]

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class TransformerBlock1(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, frnum):
        super(TransformerBlock1, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = AttentionChannel(dim, num_heads, bias, frnum)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

        self.project_out2 = nn.Conv2d(dim, 16, kernel_size=1, bias=bias)

    def forward(self, x):

        xattn =  self.attn(self.norm1(x))
        x = x + xattn
        x = x + self.ffn(self.norm2(x))

        return x

class TransformerBlock2(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, frnum):
        super(TransformerBlock2, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = AttentionSpatial(dim, num_heads, bias, frnum)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        xattn = self.attn(self.norm1(x))
        x = x + xattn
        x = x + self.ffn(self.norm2(x))
        return x

class TransformerBlock3(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, frnum):
        super(TransformerBlock3, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = AttentionCrossChannel(dim, num_heads, bias, frnum)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self,xir,xvi):

        xattn1 = self.attn(self.norm1(xir),self.norm1(xvi))[0]
        xattn2 =  self.attn(self.norm1(xir),self.norm1(xvi))[1]
        xir = xir + xattn1
        xvi = xvi + xattn2
        xir = xir + self.ffn(self.norm2(xir))
        xvi = xvi + self.ffn(self.norm2(xvi))

        return xir,xvi

class TransformerBlock4(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, frnum):
        super(TransformerBlock4, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = AttentionCrossSpatial(dim, num_heads, bias, frnum)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self,xr,xf):

        xattn1 =  self.attn(self.norm1(xr),self.norm1(xf))[0]
        xattn2 =  self.attn(self.norm1(xr),self.norm1(xf))[1]
        xr = xr + xattn1
        xf = xf + xattn2
        xr = xr + self.ffn(self.norm2(xr))
        xf = xf + self.ffn(self.norm2(xf))

        return xr,xf

class CD_conv3x3(nn.Module):
    "3x3 convolution with padding"

    def __init__(self, input_dim, output_dim, stride=1):
        super().__init__()
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(output_dim, eps=1e-5, momentum=0.1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv3x3(x)
        return x

class SELayer_2d(nn.Module):
    def __init__(self, channel, reduction):
        super(SELayer_2d, self).__init__()
        self.avg_pool = torch.nn.AdaptiveAvgPool2d(1)
        self.linear1 = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.Mish()
        )
        self.linear2 = nn.Sequential(
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, X_input):
        b, c, _, _ = X_input.size()

        y = self.avg_pool(X_input)
        y = y.view(b, c)
        y = self.linear1(y)
        y = self.linear2(y)
        y = y.view(b, c, 1, 1)

        return X_input * y.expand_as(X_input)

class Decoder(nn.Module):
    def __init__(self, in_dim,out_dim):
        super().__init__()

        self.fb = nn.Sequential(nn.Conv2d(in_dim, int(in_dim*1.5), kernel_size=3, padding=1, stride=1),
                                nn.BatchNorm2d(int(in_dim * 1.5)),
                                nn.LeakyReLU(),
                                nn.Conv2d(int(in_dim * 1.5), int(in_dim * 3), kernel_size=5, padding=4, stride=1, groups=int(in_dim * 1.5), dilation=2),
                                nn.BatchNorm2d(int(in_dim * 3)),
                                nn.ReLU(),
                                SELayer_2d(channel=int(in_dim * 3), reduction=in_dim),
                                nn.Conv2d(int(in_dim*3), out_dim, kernel_size=3, padding=1, stride=1,groups=in_dim),
                                nn.BatchNorm2d(out_dim),
                                nn.Mish())

    def forward(self, x):
        resdual = x
        x = self.fb(x)
        out = resdual + x
        return out

class CD_LayerNorm(nn.Module):  # layernorm, but done in the channel dimension #1
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) / (var + self.eps).sqrt() * self.g + self.b

class Fusion(nn.Module):

    def __init__(self, channels=64, r=4):
        super(Fusion, self).__init__()
        inter_channels = int(channels // r)

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            # nn.InstanceNorm2d(inter_channels, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            # nn.InstanceNorm2d(channels, affine=True),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)

        xo = 2 * x * wei + 2 * residual * (1 - wei)
        return xo


class CAGF(nn.Module):
    def __init__(self, inc, outc,  embed_dim,  depth=4):
        super(CAGF, self).__init__()
        self.conv_p1 = nn.Conv2d(inc, outc, kernel_size=3, padding=1, bias=True)
        self.conv_p2 = nn.Conv2d(inc, outc, kernel_size=3, padding=1, bias=True)
        self.conv_glb = nn.Conv2d(outc, inc, kernel_size=3, padding=1, bias=True)

        self.conv_matt = nn.Sequential(nn.Conv2d(outc, inc, kernel_size=3, padding=1, bias=True),
                                       nn.BatchNorm2d(inc),
                                       nn.LeakyReLU(inplace=True))
        self.conv_fuse = nn.Sequential(nn.Conv2d(2 * inc, inc, kernel_size=3, padding=1, bias=True),
                                       nn.BatchNorm2d(inc),
                                       nn.LeakyReLU(inplace=True),
                                       nn.Conv2d(inc, inc, kernel_size=3, padding=1, bias=True),
                                       nn.BatchNorm2d(inc),
                                       nn.LeakyReLU(inplace=True),
                                       nn.Conv2d(inc, inc, kernel_size=3, padding=1, bias=True),
                                       nn.BatchNorm2d(inc),
                                       nn.LeakyReLU(inplace=True))

        self.sigmoid = nn.Sigmoid()

        self.inc = inc

    def forward(self, x, glbmap):
        B, C, h, w = x.shape

        x = torch.cat([x, glbmap], dim=1)
        x = self.conv_fuse(x)
        # pred
        p1 = self.conv_p1(x)
        matt = self.sigmoid(p1)
        matt = matt * (1 - matt)
        matt = self.conv_matt(matt)
        fea = x * (1 + matt)

        # reshape x back to B,N,C
        # fea = fea.reshape(B, self.inc, -1).transpose(1, 2)
        # fea = self.tf(fea, True)
        p2 = self.conv_p2(fea)

        return p2

class GrassTransformer(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=7, stride=4, padding=3),
            CD_LayerNorm(64),
        )
        self.Trans1 = TransformerBlock1(dim=64, num_heads=8, ffn_expansion_factor=2, bias=False,LayerNorm_type='WithBias', frnum=1)
        self.Trans3 = TransformerBlock3(dim=64, num_heads=8, ffn_expansion_factor=2, bias=False,LayerNorm_type='WithBias', frnum=1)
        self.Trans4 = TransformerBlock4(dim=64, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias',frnum=1)
        self.Trans2 = TransformerBlock2(dim=64, num_heads=8, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias',frnum=1)
        self.cagf1 = CAGF(64,64,embed_dim=64)
        self.cagf2 = CAGF(64,64,embed_dim=64)
        self.fusion = Fusion(64)

        self.relu = nn.ReLU(inplace=True)
        self.conv3x3_1 = CD_conv3x3(input_dim=64,output_dim=48)
        self.conv3x3_2 = CD_conv3x3(input_dim=48, output_dim=32)


    def forward(self, x, y):
        b, c, h, w = x.shape

        residualx = x
        residualy = y
        x = self.down1(x)
        y = self.down1(y)

        x_1 = self.Trans1(x)
        x_2 = self.Trans2(x)

        y_1 = self.Trans1(y)
        y_2 = self.Trans2(y)

        x_31, y_31 = self.Trans3(x,y)
        x_32, y_32 = self.Trans4(x,y)
        x_S = self.cagf1(x_1,x_2)
        x_D = self.cagf2(x_31,x_32)
        x = self.fusion(x_S,x_D)

        y_S = self.cagf1(y_1, y_2)
        y_D = self.cagf2(y_31, y_32)
        y = self.fusion(y_S, y_D)
        # x, y = self.cdtb2(self.down2(x), self.down2(y))

        x = F.interpolate(x, mode='bilinear', size=(x.shape[2] * 2, x.shape[3] * 2))
        x = self.conv3x3_1(x)
        x = F.interpolate(x, mode='bilinear', size=(residualx.shape[2], residualx.shape[3]))
        x = self.conv3x3_2(x)
        x = x + residualx
        x = self.relu(x)

        y = F.interpolate(y, mode='bilinear', size=(y.shape[2] * 2, y.shape[3] * 2))
        y = self.conv3x3_1(y)
        y = F.interpolate(y, mode='bilinear', size=(residualy.shape[2], residualy.shape[3]))
        y = self.conv3x3_2(y)
        y = y + residualy
        y = self.relu(y)

        return x, y

class Network(nn.Module):
    def __init__(self, base_dim=32, dropout=0.):
        super(Network, self).__init__()
        self.Conv = nn.Sequential(nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1),
                    nn.BatchNorm2d(32, eps=1e-5, momentum=0.1),
                    nn.ReLU(inplace=True)
                    )
        self.SRT = GrassTransformer()
        self.mef = MEF(dim=64, steps=4)# 专家数量为：steps * num_ops
        self.decoder = Decoder(64,64)

        self.ReconstructD = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=3, padding=1, stride=1),
            nn.Sigmoid()
        )

    def forward(self, A, B):
        A,B = self.Conv(A),self.Conv(B)
        A,B = self.SRT(A,B)
        out = torch.cat([A,B],dim=1)
        out = self.mef(out)
        out = self.decoder(out)
        out =self.ReconstructD(out)

        return out

if __name__ == '__main__':
    test_tensor_A = torch.rand((1, 3, 520, 520)).to(DEVICE)
    test_tensor_B = torch.rand((1, 3, 520, 520)).to(DEVICE)
    model = Network().to(DEVICE)
    model(test_tensor_A, test_tensor_B)
    print(model)
    flops, params = profile(model, inputs=(test_tensor_A, test_tensor_B))
    flops, params = clever_format([flops, params], "%.3f")
    print('flops: {}, params: {}'.format(flops, params))
    Pre = model(test_tensor_A, test_tensor_B)
    print(Pre.shape)