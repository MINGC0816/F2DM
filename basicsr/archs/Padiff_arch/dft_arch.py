import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
import math
from einops import rearrange


# from wavelet import DWT, IWT
def Normalize(x):
    ymax = 255
    ymin = 0
    xmax = x.max()
    xmin = x.min()
    return (ymax - ymin) * (x - xmin) / (xmax - xmin) + ymin


def dwt_init(x):
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4

    return torch.cat((x_LL, x_HL, x_LH, x_HH), 0)


# 使用哈尔 haar 小波变换来实现二维离散小波
def iwt_init(x):
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch, out_channel, out_height, out_width = int(in_batch / (r ** 2)), in_channel, r * in_height, r * in_width
    x1 = x[0:out_batch, :, :] / 2
    x2 = x[out_batch:out_batch * 2, :, :, :] / 2
    x3 = x[out_batch * 2:out_batch * 3, :, :, :] / 2
    x4 = x[out_batch * 3:out_batch * 4, :, :, :] / 2

    h = torch.zeros([out_batch, out_channel, out_height,
                     out_width]).float().to(x.device)

    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4

    return h


class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False  # 信号处理，非卷积运算，不需要进行梯度求导

    def forward(self, x):
        return dwt_init(x)


class IWT(nn.Module):
    def __init__(self):
        super(IWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return iwt_init(x)


class Depth_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Depth_conv, self).__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=1,
            groups=in_ch
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=0,
            groups=1
        )

    def forward(self, input):
        out = self.depth_conv(input)
        out = self.point_conv(out)
        return out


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
        return x / torch.sqrt(sigma + 1e-5) * self.weight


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
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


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


##########################################################################
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_factor)

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x = F.gelu(x)
        x = self.project_out(x)
        return x


class HFGA(nn.Module):
    def __init__(self, dim, num_heads=4, bias=True, reduction=4):
        super(HFGA, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # QKV 生成 + 局部空间建模
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)

        # 内部高频引导卷积（用输入特征生成增强信息）
        self.guide_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True)

        # 动态门控
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, bias=False),
            nn.Sigmoid()
        )

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        # 高频增强（用输入特征生成 guide）
        guide = torch.tanh(self.guide_conv(x))
        x = x * (1 + guide)

        # QKV
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # 多头 reshape
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        # L2 归一化
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # 注意力矩阵 + 温度缩放
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        # 注意力加权
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        # 动态门控
        out = out * self.gate(out)

        # 残差输出
        out = self.project_out(out) + x
        return out


##########################################################################
def get_angles(pos, i, d_model):
    angle_rates = 1 / np.power(10000, 2 * (i // 2) / np.float32(d_model))
    return pos * angle_rates


def positional_encoding(position, d_model):
    angle_rads = get_angles(np.arange(position)[:, np.newaxis],
                            np.arange(d_model)[np.newaxis, :],
                            d_model)
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    pos_encoding = angle_rads[:, np.newaxis, :]
    return torch.tensor(pos_encoding, dtype=torch.float32)


def get_timestep_embedding(timesteps, embedding_dim):
    """
    This matches the implementation in Denoising Diffusion Probabilistic Models:
    From Fairseq.
    Build sinusoidal embeddings.
    This matches the implementation in tensor2tensor, but differs slightly
    from the description in Section 3.5 of "Attention Is All You Need".
    """
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


def nonlinearity(x):
    return x * torch.sigmoid(x)

class DTB(nn.Module):
    def __init__(self, dim, num_heads, ffn_factor, bias, LayerNorm_type):
        super(DTB, self).__init__()
        # 归一化层
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        # 注意力模块（兼容原接口）
        self.attn = HFGA(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        # FeedForward 模块
        self.ffn = FeedForward(dim, ffn_factor, bias)

    def forward(self, x):
        # 注意力 + 残差
        x = x + self.attn(self.norm1(x))
        # FFN + 残差
        x = x + self.ffn(self.norm2(x))
        return x


##########################################################################
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x


##########################################################################
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


# handle multiple input 处理多个input
class MySequential(nn.Sequential):
    def forward(self, *inputs):
        for module in self._modules.values():
            if type(inputs) == tuple:
                inputs = module(*inputs)
            else:
                inputs = module(inputs)
        return inputs


class DFTHL1(nn.Module):
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[4, 6, 6, 8],
                 heads=[1, 2, 4, 8],
                 ffn_factor=4.0,
                 bias=False,
                 LayerNorm_type='WithBias',
                 dual_pixel_task=False
                 ):

        super(DFTHL1, self).__init__()
        # 低
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.patch_embed1 = OverlapPatchEmbed(inp_channels, dim)
        # 低
        self.encoder_level1 = FRDB(nChannels=dim)

        self.encoder_level11 = MySequential(*[
            DTB(dim=dim, num_heads=heads[0], ffn_factor=ffn_factor, bias=bias,
                LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2
        self.down1_21 = Downsample(dim)

        self.encoder_level2 = FRDB(nChannels=dim * 2 ** 1)

        self.encoder_level21 = MySequential(*[
            DTB(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_factor=ffn_factor,
                bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.down2_31 = Downsample(int(dim * 2 ** 1))

        self.encoder_level3 = FRDB(nChannels=dim * 2 ** 2)

        self.encoder_level31 = MySequential(*[
            DTB(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_factor=ffn_factor,
                bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.down3_41 = Downsample(int(dim * 2 ** 2))

        self.latent = FRDB(nChannels=dim * 2 ** 2)

        self.latent1 = MySequential(*[
            DTB(dim=int(dim * 2 ** 2), num_heads=heads[3], ffn_factor=ffn_factor,
                bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.cross_attention0 = cross_attention(dim=int(dim * 2 ** 2), num_heads=8)

        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        self.up4_31 = Upsample(int(dim * 2 ** 3))

        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.reduce_chan_level31 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)

        self.decoder_level3 = FRDB(nChannels=dim * 2 ** 2)

        self.decoder_level31 = MySequential(*[
            DTB(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_factor=ffn_factor,
                bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        self.up3_21 = Upsample(int(dim * 2 ** 2))

        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.reduce_chan_level21 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)

        self.decoder_level2 = FRDB(nChannels=dim * 2 ** 1)

        self.decoder_level21 = MySequential(*[
            DTB(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_factor=ffn_factor,
                bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)
        self.up2_11 = Upsample(int(dim * 2 ** 1))

        self.decoder_level1 = FRDB(nChannels=dim * 2 ** 1)

        self.decoder_level11 = MySequential(*[
            DTB(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_factor=ffn_factor,
                bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        #### For Dual-Pixel Defocus Deblurring Task ####
        self.dual_pixel_task = dual_pixel_task
        if self.dual_pixel_task:
            self.skip_conv = nn.Conv2d(dim, int(dim * 2 ** 1), kernel_size=1, bias=bias)
        ###########################

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        self.output1 = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        self.upH1 = Upsample(int(dim * 2 ** 2))
        self.upL1 = Upsample(int(dim * 2 ** 2))
        # self.upL2 = Upsample(int(dim * 2 ** 2))
        # self.upH2 = Upsample(int(dim * 2 ** 2))

    def forward(self, inp_img):

        dwt, idwt = DWT(), IWT()

        input_img = inp_img[:, :3, :, :]
        n, c, h, w = input_img.shape

        input_dwt = dwt(input_img)
        input_LL, input_high0 = input_dwt[:n, ...], input_dwt[n:, ...]

        inp_enc_level1 = self.patch_embed(input_LL)

        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        inp_enc_level2 = self.down1_2(out_enc_level1)

        out_enc_level2 = self.encoder_level2(inp_enc_level2)
        inp_enc_level3 = self.down2_3(out_enc_level2)

        inp_enc_level11 = self.patch_embed1(input_high0)
        out_enc_level11 = self.encoder_level11(inp_enc_level11)
        inp_enc_level21 = self.down1_21(out_enc_level11)
        out_enc_level21 = self.encoder_level21(inp_enc_level21)
        inp_enc_level31 = self.down2_31(out_enc_level21)

        x_HH, x_LL = self.cross_attention0(inp_enc_level3, inp_enc_level31)
        x_LL1 = self.upL1(x_LL)
        x_HH1 = self.upH1(x_HH)

        latent = self.latent(inp_enc_level3)

        latent1 = self.latent1(inp_enc_level31)

        inp_dec_level2 = self.up3_2(latent + x_LL)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2 + x_LL1)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        if self.dual_pixel_task:
            out_dec_level1 = out_dec_level1 + self.skip_conv(inp_enc_level1)
            out_dec_level1 = self.output(out_dec_level1)
        ###########################
        else:
            out_dec_level1 = self.output(out_dec_level1)

        x_HH = torch.cat((x_HH, x_HH, x_HH), dim=0)

        inp_dec_level21 = self.up3_21(latent1 + x_HH)
        inp_dec_level21 = torch.cat([inp_dec_level21, out_enc_level21], 1)
        inp_dec_level21 = self.reduce_chan_level21(inp_dec_level21)
        out_dec_level21 = self.decoder_level21(inp_dec_level21)
        x_HH1 = torch.cat((x_HH1, x_HH1, x_HH1), dim=0)
        inp_dec_level11 = self.up2_11(out_dec_level21 + x_HH1)
        inp_dec_level11 = torch.cat([inp_dec_level11, out_enc_level11], 1)
        out_dec_level11 = self.decoder_level11(inp_dec_level11)

        #### For Dual-Pixel Defocus Deblurring Task ####

        out_dec_level11 = self.output(out_dec_level11)

        out_dec_level = idwt(torch.cat((out_dec_level1, out_dec_level11), dim=0))

        return out_dec_level, out_dec_level1, out_dec_level11


class cross_attention(nn.Module):
    def __init__(self, dim, num_heads, window_size=8, dropout=0.):
        super(cross_attention, self).__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"The hidden size ({dim}) is not a multiple of the number of attention heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size

        # hidden -> ctx
        self.query = Depth_conv(dim, dim)
        self.key = Depth_conv(dim, dim)
        self.valueh = Depth_conv(dim, dim)
        self.valuel = Depth_conv(dim, dim)

        # ctx -> hidden
        self.query_ctx = Depth_conv(dim, dim)
        self.key_ctx = Depth_conv(dim, dim)
        self.valueh_ctx = Depth_conv(dim, dim)
        self.valuel_ctx = Depth_conv(dim, dim)

        self.dropout = nn.Dropout(dropout)

        # 可学习融合参数
        self.alpha_H = nn.Parameter(torch.tensor(0.5))
        self.alpha_L = nn.Parameter(torch.tensor(0.5))

    def _window_partition(self, x):
        N, C, H, W = x.shape
        ws = self.window_size
        # pad if H/W not divisible by window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        N, C, H_pad, W_pad = x.shape
        x = x.view(N, C, H_pad//ws, ws, W_pad//ws, ws)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()  # N, Hws, Wws, ws, ws, C
        x = x.view(-1, C, ws, ws)  # num_windows*N, C, ws, ws
        return x, H_pad, W_pad

    def _window_reverse(self, x, H_pad, W_pad, H_orig, W_orig):
        ws = self.window_size
        N = int(x.shape[0] / (H_pad//ws * W_pad//ws))
        x = x.view(N, H_pad//ws, W_pad//ws, x.shape[1], ws, ws)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(N, x.shape[1], H_pad, W_pad)
        return x[:, :, :H_orig, :W_orig]  # 去掉 padding

    def _cross_attn(self, Q, K, V):
        # Q,K,V: N*num_windows, C, ws, ws
        Nw, C, ws, _ = Q.shape
        # flatten spatial 把每个窗口的 ws×ws 展平成序列长度 L = ws*ws
        Q = Q.view(Nw, C, ws*ws).permute(0, 2, 1)  # Nw, seq_len, C
        K = K.view(Nw, C, ws*ws).permute(0, 2, 1)
        V = V.view(Nw, C, ws*ws).permute(0, 2, 1)

        # reshape for multi-head
        Q = Q.view(Nw, ws*ws, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(Nw, ws*ws, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(Nw, ws*ws, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.permute(0, 2, 1, 3).contiguous().view(Nw, ws*ws, C)
        out = out.permute(0, 2, 1).contiguous().view(Nw, C, ws, ws)
        return out

    def forward(self, hidden_states, ctx):
        N, C, H, W = hidden_states.shape
        n = N
        # ctx 合并 合并高频子带
        ctx1 = ctx[:n, ...]
        ctx2 = ctx[n:2*n, ...]
        ctx3 = ctx[2*n:, ...]
        ctx_sum = ctx1 + ctx2 + ctx3

        # 分窗
        hs_win, H_pad, W_pad = self._window_partition(hidden_states)
        ctx_win, _, _ = self._window_partition(ctx_sum)

        # hidden -> ctx
        Q_h = self.query(hs_win)
        K_c = self.key(ctx_win)
        V_hc = self.valueh(ctx_win)
        V_hl = self.valuel(hs_win)

        out_h2c_h = self._cross_attn(Q_h, K_c, V_hc)
        out_h2c_l = self._cross_attn(Q_h, K_c, V_hl)

        # ctx -> hidden
        Q_c = self.query_ctx(ctx_win)
        K_h = self.key_ctx(hs_win)
        V_ch = self.valueh_ctx(hs_win)
        V_cl = self.valuel_ctx(ctx_win)

        out_c2h_h = self._cross_attn(Q_c, K_h, V_ch)
        out_c2h_l = self._cross_attn(Q_c, K_h, V_cl)

        # 合并窗口
        out_h2c_h = self._window_reverse(out_h2c_h, H_pad, W_pad, H, W)
        out_h2c_l = self._window_reverse(out_h2c_l, H_pad, W_pad, H, W)
        out_c2h_h = self._window_reverse(out_c2h_h, H_pad, W_pad, H, W)
        out_c2h_l = self._window_reverse(out_c2h_l, H_pad, W_pad, H, W)

        # 可学习融合
        HH = self.alpha_H * out_h2c_h + (1 - self.alpha_H) * out_c2h_h
        LL = self.alpha_L * out_h2c_l + (1 - self.alpha_L) * out_c2h_l

        return HH, LL



class make_fdense(nn.Module):
    def __init__(self, nChannels, growthRate, kernel_size=1):
        super(make_fdense, self).__init__()
        # self.conv = nn.Conv2d(nChannels, growthRate, kernel_size=kernel_size, padding=(kernel_size - 1) // 2,
        # bias=False)
        self.conv = nn.Sequential(
            nn.Conv2d(nChannels, growthRate, kernel_size=kernel_size, padding=(kernel_size - 1) // 2,
                      bias=False), nn.BatchNorm2d(growthRate)
        )
        self.bat = nn.BatchNorm2d(growthRate),
        self.leaky = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        out = self.leaky(self.conv(x))
        out = torch.cat((x, out), 1)
        return out


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)

    def forward(self, x):
        # 全局池化得到通道描述
        s = self.avg(x)
        s = F.relu(self.fc1(s), inplace=True)
        s = self.fc2(s)
        return s


class APEBlock(nn.Module):
    """Amplitude-Phase Enhancement (APE) 模块"""
    def __init__(self, channels):
        super().__init__()
        self.eps = 1e-8

        # 幅值分支
        self.amp_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        # 相位分支
        self.phase_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        # 差分调制
        self.ca_for_phase_diff = ChannelAttention(channels)  # (P'-P) → 调制 A'
        self.ca_for_amp_diff = ChannelAttention(channels)    # (A'-A) → 调制 P'

        # 空间分支
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # ---------------- 空间分支 ----------------
        s_out = self.spatial_branch(x)

        # ---------------- 频域分解 ----------------
        X_freq = torch.fft.fft2(x, norm="ortho")
        A = torch.abs(X_freq).clamp_min(self.eps)   # 幅值
        P = torch.angle(X_freq)                     # 相位

        # ---------------- 分支增强 ----------------
        A_prime = self.amp_conv(A)
        P_prime = self.phase_conv(P)

        # ---------------- 差分交互 ----------------
        amp_diff = A_prime - A
        phase_diff = P_prime - P

        # 通道注意力得到交互权重
        w_a = self.ca_for_phase_diff(phase_diff)
        w_a = F.softmax(w_a.view(B, C), dim=1).view(B, C, 1, 1)

        w_p = self.ca_for_amp_diff(amp_diff)
        w_p = F.softmax(w_p.view(B, C), dim=1).view(B, C, 1, 1)

        # ---------------- 交叉调制 ----------------
        A_hat = (A_prime * (1 + w_a)).clamp_min(self.eps)
        P_hat = P_prime * (1 + w_p)

        # ---------------- iFFT重建 ----------------
        X_hat_freq = torch.polar(A_hat, P_hat)
        freq_out = torch.fft.ifft2(X_hat_freq, norm="ortho").real

        # ---------------- 融合输出 ----------------
        return s_out + freq_out


# FRDB 替换版
class FRDB(nn.Module):
    def __init__(self, nChannels, nDenselayer=1, growthRate=32):
        super(FRDB, self).__init__()
        self.SRDB = SRDB(nChannels)
        self.ape = APEBlock(nChannels)

    def forward(self, x):
        x = self.SRDB(x)
        out = self.ape(x) + x  # 残差连接
        return out


class SRDB(nn.Module):
    def __init__(self, nChannels, growthRate=64):
        super(SRDB, self).__init__()
        nChannels_ = nChannels
        modules1 = []
        self.conv1 = nn.Conv2d(nChannels, growthRate, kernel_size=1, padding=(1 - 1) // 2,
                               bias=False)
        self.conv2 = nn.Conv2d(nChannels, growthRate, kernel_size=3, padding=(3 - 1) // 2,
                               bias=False)
        self.conv3 = nn.Conv2d(nChannels, growthRate, kernel_size=5, padding=(5 - 1) // 2,
                               bias=False)

        self.conv6 = nn.Conv2d(growthRate * 3, nChannels, kernel_size=1, padding=(1 - 1) // 2,
                               bias=False)
        self.leaky1 = nn.LeakyReLU(0.1, inplace=True)
        self.leaky2 = nn.LeakyReLU(0.1, inplace=True)
        self.leaky3 = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        # x_1=self.bat1(self.conv1(x))
        x_1 = self.leaky1(self.conv1(x))
        x_2 = self.leaky2(self.conv2(x))
        x_3 = self.leaky3(self.conv3(x))
        x_0 = torch.cat((x_1, x_2, x_3), dim=1)

        x_0 = self.conv6(x_0)

        out = x_0 + x
        return out

