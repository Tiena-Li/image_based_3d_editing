from inspect import isfunction
import math
import torch
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange, repeat
from typing import Optional, Any

from .diffusionmodules.util import checkpoint


try:
    import xformers
    import xformers.ops

    XFORMERS_IS_AVAILBLE = True
except:
    XFORMERS_IS_AVAILBLE = False

# CrossAttn precision handling
import os

_ATTN_PRECISION = os.environ.get("ATTN_PRECISION", "fp32")


def exists(val):
    return val is not None


def uniq(arr):
    return {el: True for el in arr}.keys()


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def max_neg_value(t):
    return -torch.finfo(t.dtype).max


def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


# feedforward
class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = (
            nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU())
            if not glu
            else GEGLU(dim, inner_dim)
        )

        self.net = nn.Sequential(
            project_in, nn.Dropout(dropout), nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def Normalize(in_channels):
    return torch.nn.GroupNorm(
        num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
    )


class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.k = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.v = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.proj_out = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b, c, h, w = q.shape
        q = rearrange(q, "b c h w -> b (h w) c")
        k = rearrange(k, "b c h w -> b c (h w)")
        w_ = torch.einsum("bij,bjk->bik", q, k)

        w_ = w_ * (int(c) ** (-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = rearrange(v, "b c h w -> b c (h w)")
        w_ = rearrange(w_, "b i j -> b j i")
        h_ = torch.einsum("bij,bjk->bik", v, w_)
        h_ = rearrange(h_, "b c (h w) -> b c h w", h=h)
        h_ = self.proj_out(h_)

        return x + h_


class MemoryEfficientCrossAttention(nn.Module):
    # https://github.com/MatthieuTPHR/diffusers/blob/d80b531ff8060ec1ea982b65a1b8df70f73aa67c/src/diffusers/models/attention.py#L223
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0, **kwargs):
        super().__init__()
        print(
            f"Setting up {self.__class__.__name__}. Query dim is {query_dim}, context_dim is {context_dim} and using "
            f"{heads} heads."
        )
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.dim_head = dim_head
        
        self.with_ip = kwargs.get("with_ip", False)
        if self.with_ip and (context_dim is not None):
            self.to_k_ip = nn.Linear(context_dim, inner_dim, bias=False)
            self.to_v_ip = nn.Linear(context_dim, inner_dim, bias=False)
            self.ip_dim= kwargs.get("ip_dim", 16)
            self.ip_weight = kwargs.get("ip_weight", 1.0)

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )
        self.attention_op: Optional[Any] = None

    def forward(self, x, context=None, mask=None, source=None, attn_alpha=0.0): # attn1: x [1, 5120, 320], attn2: x [5, 1024, 320]
        q = self.to_q(x)
        
        has_ip = self.with_ip and (context is not None) # attn1: self-attn no context, attn2: cross-attn context [5, 93, 1024]
        if has_ip: # here is to seperate text token and img token, if has img_cond
            # context dim [(b frame_num), (77 + img_token), 1024], 77 is the num of text token, 16 is the num of img token, 1024 is dim_num of token
            token_len = context.shape[1] # 93
            context_ip = context[:, -self.ip_dim:, :] # [5, 16, 1024]
            k_ip = self.to_k_ip(context_ip) # [5, 16, 320]
            v_ip = self.to_v_ip(context_ip) # [5, 16, 320]
            context = context[:, :(token_len - self.ip_dim), :] # [5, 77, 1024]

        context = default(context, x)
        k = self.to_k(context) # attn2: k [5, 77, 320]
        v = self.to_v(context) # attn2: v [5, 77, 320]

        b, _, _ = q.shape # attn2: q [5, 1024, 320]
        q, k, v = map( # attn1: [5, 5120, 64], attn2: q [5, 1024, 320] -> [25, 1024, 64], k [5, 77, 320]->[25, 77, 64], v [5, 77, 320]->[25, 77, 64]
            lambda t: t.unsqueeze(3)
            .reshape(b, t.shape[1], self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, t.shape[1], self.dim_head)
            .contiguous(),
            (q, k, v),
        )

        recorder = getattr(self, "_attention_recorder", None)

        # actually compute the attention, what we cannot get enough of
        out = xformers.ops.memory_efficient_attention( # attn1: out [5, 5120, 64], attn2: out [25, 1024, 64]
            q, k, v, attn_bias=None, op=self.attention_op
        )

        if attn_alpha > 0.0:
            if attn_alpha > 1.0:
                raise ValueError("attn_alpha cannot be more than 1")
            if source is None:
                raise ValueError("source cannot be empty with attn_alpha > 0")
            source_q = self.to_q(source)
            source_k = self.to_k(source)
            source_q, source_k = map(
                        lambda t: t.unsqueeze(2)
                        .reshape(b, t.shape[1], self.heads, self.dim_head)
                        .permute(0, 2, 1, 3)
                        .reshape(b * self.heads, t.shape[1], self.dim_head)
                        .contiguous(),
                        (source_q, source_k),
                    )
            source_based_out = xformers.ops.memory_efficient_attention( # attn1: out [5, 5120, 64], attn2: out [25, 1024, 64]
                source_q, source_k, v, attn_bias=None, op=self.attention_op
            )
            out = torch.lerp(out, source_based_out, attn_alpha)
            
        if recorder is not None:
            recorder(self, q, k, "main", v=v, av=out)
        
        if has_ip:
            k_ip, v_ip = map( # [5, 16, 320] -> [25, 16, 64]
                lambda t: t.unsqueeze(3) # k_ip, v_ip from above [5, 16, 320], 320 = 5 heads × 64
                .reshape(b, t.shape[1], self.heads, self.dim_head) # [5, 16, 320] -> [5, 16, 5, 64]
                .permute(0, 2, 1, 3) # [5, 5, 16, 64]: [frame_num, head, img_cond_token, head_dim]
                .reshape(b * self.heads, t.shape[1], self.dim_head) # [25, 16, 64], 25 = 5 * 5
                .contiguous(),
                (k_ip, v_ip),
            )
            # actually compute the attention, what we cannot get enough of
            out_ip = xformers.ops.memory_efficient_attention( # [25, 1024, 64]
                q, k_ip, v_ip, attn_bias=None, op=self.attention_op
            )
            if recorder is not None:
                recorder(self, q, k_ip, "image", v=v_ip, av=out_ip)
            out = out + self.ip_weight * out_ip
            

        # attn1
        # Q/K/V: [5, 5120, 64]
        # attention Q @ K:[5, 5120, 64] @ [5, 64, 5120] → [5, 5120, 5120]
        # out = attention @ V: [5, 5120, 5120] @ [5, 5120, 64] → [5, 5120, 64]

        # attn2
        # Q: [25, 1024, 64]
        # txt branch
        # K/V: [25, 77, 64]
        # attention Q @ Kᵀ: [25, 1024, 64] @ [25, 64, 77] → [25, 1024, 77]
        # out = attention @ V: [25, 1024, 77] @ [25, 77, 64] → [25, 1024, 64]
        # img branch
        # K_ip/V_ip: [25, 16, 64]
        # attention Q @ K_ipᵀ: [25, 1024, 64] @ [25, 64, 16] → [25, 1024, 16]
        # out_ip = attention @ V_ip: [25, 1024, 16] @ [25, 16, 64] → [25, 1024, 64]

        if exists(mask):
            raise NotImplementedError
        out = ( # attn1: [1, 5120, 320], attn2: [5, 1024, 320]
            out.unsqueeze(0)
            .reshape(b, self.heads, out.shape[1], self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, out.shape[1], self.heads * self.dim_head)
        )
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        d_head,
        dropout=0.0,
        context_dim=None,
        gated_ff=True,
        checkpoint=True,
        disable_self_attn=False,
        **kwargs
    ):
        super().__init__()
        assert XFORMERS_IS_AVAILBLE, "xformers is not available"
        attn_cls = MemoryEfficientCrossAttention
        self.disable_self_attn = disable_self_attn
        self.attn1 = attn_cls(
            query_dim=dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
            context_dim=context_dim if self.disable_self_attn else None,
        )  # is a self-attention if not self.disable_self_attn
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = attn_cls(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
            **kwargs
        )  # is self-attn if context is none
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None):
        return checkpoint(
            self._forward, (x, context), self.parameters(), self.checkpoint
        )

    def _forward(self, x, context=None):
        x = (
            self.attn1(
                self.norm1(x), context=context if self.disable_self_attn else None
            )
            + x
        )
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class SpatialTransformer(nn.Module):
    """
    Transformer block for image-like data.
    First, project the input (aka embedding)
    and reshape to b, t, d.
    Then apply standard transformer action.
    Finally, reshape to image
    NEW: use_linear for more efficiency instead of the 1x1 convs
    """

    def __init__(
        self,
        in_channels,
        n_heads,
        d_head,
        depth=1,
        dropout=0.0,
        context_dim=None,
        disable_self_attn=False,
        use_linear=False,
        use_checkpoint=True,
        **kwargs
    ):
        super().__init__()
        if exists(context_dim) and not isinstance(context_dim, list):
            context_dim = [context_dim]
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)
        if not use_linear:
            self.proj_in = nn.Conv2d(
                in_channels, inner_dim, kernel_size=1, stride=1, padding=0
            )
        else:
            self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    inner_dim,
                    n_heads,
                    d_head,
                    dropout=dropout,
                    context_dim=context_dim[d],
                    disable_self_attn=disable_self_attn,
                    checkpoint=use_checkpoint,
                    **kwargs
                )
                for d in range(depth)
            ]
        )
        if not use_linear:
            self.proj_out = zero_module(
                nn.Conv2d(inner_dim, in_channels, kernel_size=1, stride=1, padding=0)
            )
        else:
            self.proj_out = zero_module(nn.Linear(in_channels, inner_dim))
        self.use_linear = use_linear

    def forward(self, x, context=None):
        # note: if no context is given, cross-attention defaults to self-attention
        if not isinstance(context, list):
            context = [context]
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        if not self.use_linear:
            x = self.proj_in(x)
        x = rearrange(x, "b c h w -> b (h w) c").contiguous()
        if self.use_linear:
            x = self.proj_in(x)
        for i, block in enumerate(self.transformer_blocks):
            x = block(x, context=context[i])
        if self.use_linear:
            x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w).contiguous()
        if not self.use_linear:
            x = self.proj_out(x)
        return x + x_in


class BasicTransformerBlock3D(BasicTransformerBlock):
    def forward(self, x, context=None, num_frames=1, attn1_alpha=0.0, source=None):
        return checkpoint(
            self._forward, (x, context, num_frames, attn1_alpha, source), self.parameters(), self.checkpoint
        )

    def _forward(self, x, context=None, num_frames=1, attn1_alpha=0.0, source=None):
        x = rearrange(x, "(b f) l c -> b (f l) c", f=num_frames).contiguous()
        if source is not None and attn1_alpha:
            source = self.norm1(rearrange(source, "(b f) l c -> b (f l) c", f=num_frames))
        x = self.attn1(
            self.norm1(x), context=context if self.disable_self_attn else None,
            source=source, attn_alpha=attn1_alpha,
        ) + x
        x = rearrange(x, "b (f l) c -> (b f) l c", f=num_frames).contiguous()
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class SpatialTransformer3D(nn.Module):
    """3D self-attention"""

    def __init__(
        self,
        in_channels,
        n_heads,
        d_head,
        depth=1,
        dropout=0.0,
        context_dim=None,
        disable_self_attn=False,
        use_linear=False,
        use_checkpoint=True,
        **kwargs
    ):
        super().__init__()
        if exists(context_dim) and not isinstance(context_dim, list):
            context_dim = [context_dim]
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)
        if not use_linear:
            self.proj_in = nn.Conv2d(
                in_channels, inner_dim, kernel_size=1, stride=1, padding=0
            )
        else:
            self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock3D(
                    inner_dim,
                    n_heads,
                    d_head,
                    dropout=dropout,
                    context_dim=context_dim[d],
                    disable_self_attn=disable_self_attn,
                    checkpoint=use_checkpoint,
                    **kwargs
                )
                for d in range(depth)
            ]
        )
        if not use_linear:
            self.proj_out = zero_module(
                nn.Conv2d(inner_dim, in_channels, kernel_size=1, stride=1, padding=0)
            )
        else:
            self.proj_out = zero_module(nn.Linear(in_channels, inner_dim))
        self.use_linear = use_linear

    def forward(self, x, context=None, num_frames=1, attn1_alpha=0.0):
        # note: if no context is given, cross-attention defaults to self-attention
        if not isinstance(context, list):
            context = [context]
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        if not self.use_linear:
            x = self.proj_in(x)
        x = rearrange(x, "b c h w -> b (h w) c").contiguous()
        if self.use_linear:
            x = self.proj_in(x)
        for i, block in enumerate(self.transformer_blocks):
            if attn1_alpha and not block.disable_self_attn:
                if b % (2 * num_frames):
                    raise ValueError("attn1 transfer expects a paired [sources, targets] U-Net batch")
                source, target = x.chunk(2)
                src_ctx, tgt_ctx = context[i].chunk(2) if context[i] is not None else (None, None)
                next_source = block(source, context=src_ctx, num_frames=num_frames)
                target = block(target, context=tgt_ctx, num_frames=num_frames,
                               source=source, attn1_alpha=attn1_alpha)
                x = torch.cat((next_source, target))
            else:
                x = block(x, context=context[i], num_frames=num_frames)
        if self.use_linear:
            x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w).contiguous()
        if not self.use_linear:
            x = self.proj_out(x)
        return x + x_in
