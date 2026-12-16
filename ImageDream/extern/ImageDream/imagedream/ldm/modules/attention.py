from inspect import isfunction
import math
import torch
import torch.nn.functional as F
from torch import nn, einsum
from torch.utils.checkpoint import checkpoint as torch_checkpoint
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

    def _split_heads(self, t):
        """Flatten heads into the batch dimension for xFormers."""
        b, n, _ = t.shape
        return (
            t.reshape(b, n, self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, n, self.dim_head)
            .contiguous()
        )

    def mixed_attention(
        self, q, k, v, source_q=None, source_k=None, alpha=0.0,
        *, branch="main",
    ):
        """Blend attention maps using target values for both terms."""
        def attend(query, key):
            return xformers.ops.memory_efficient_attention(
                query, key, v, attn_bias=None, op=self.attention_op
            )

        if alpha == 1:
            q, k = source_q, source_k

        out = attend(q, k)

        if 0 < alpha < 1:
            source_out = attend(source_q, source_k)
            out = torch.lerp(out, source_out, alpha)

        recorder = getattr(self, "_attention_recorder", None)
        if recorder is not None:
            recorder(self, q, k, branch, v=v, av=out)

        return out

    def forward(self, x, context=None, mask=None, source=None, source_context=None, attn_alpha=0.0,
                ip_attn_alpha=0.0
    ):
        """Transfer self-attention or only the image branch of cross-attention."""
        if mask is not None:
            raise NotImplementedError

        if not (0 <= attn_alpha <= 1 and 0 <= ip_attn_alpha <= 1):
            raise ValueError("Attention weights must be in [0, 1]")

        has_ip = self.with_ip and self.ip_dim > 0 and context is not None

        if attn_alpha and context is not None:
            raise ValueError("attn_alpha is only for self-attention")
        if ip_attn_alpha and (
            not has_ip or not isinstance(source_context, torch.Tensor)
            or source_context.shape != context.shape
            or source_context.device != context.device
            or source_context.dtype != context.dtype
        ):
            raise ValueError("Expected aligned source and target image conditioning")

        source_q = None
        if attn_alpha or ip_attn_alpha:
            if (not isinstance(source, torch.Tensor) or source.shape != x.shape
                    or source.dtype != x.dtype or source.device != x.device):
                raise ValueError("Source must match x in shape, dtype and device")
            source_q = self._split_heads(self.to_q(source))

        if has_ip:
            context_ip = context[:, -self.ip_dim:, :]
            context = context[:, :-self.ip_dim, :]

        context = default(context, x)
        v = self._split_heads(self.to_v(context))

        # Only full self-attention transfer can skip target Q and K.
        # Text attention still needs both when switching the image map.
        q = k = source_k = None
        if attn_alpha < 1:
            q = self._split_heads(self.to_q(x))
            k = self._split_heads(self.to_k(context))

        if attn_alpha > 0:
            source_k = self._split_heads(self.to_k(source))

        out = self.mixed_attention(
            q, k, v, source_q, source_k, alpha=attn_alpha,
        )

        if has_ip:
            v_ip = self._split_heads(self.to_v_ip(context_ip))

            # Always keep target image values, even at full transfer.
            k_ip = source_k_ip = None
            if ip_attn_alpha < 1:
                k_ip = self._split_heads(self.to_k_ip(context_ip))

            if ip_attn_alpha > 0:
                source_ip = source_context[:, -self.ip_dim:, :]
                source_k_ip = self._split_heads(self.to_k_ip(source_ip))

            out_ip = self.mixed_attention(
                q, k_ip, v_ip, source_q, source_k_ip,
                alpha=ip_attn_alpha, branch="image",
            )
            out = out + self.ip_weight * out_ip

        b, n, _ = x.shape
        out = (
            out.reshape(b, self.heads, n, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, n, self.heads * self.dim_head)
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
    def forward(self, x, context=None, num_frames=1, attn1_alpha=0.0, source=None,
                attn2_kwargs=None, return_attn2_input=False):
        if self.disable_self_attn or attn1_alpha is None:
            attn1_alpha = 0.0
        if self.disable_self_attn:
            # Cross-attention uses a separate context for each frame.
            num_frames = 1
        args = (x, context, num_frames, attn1_alpha, source,
                attn2_kwargs, return_attn2_input)
        if self.checkpoint and torch.is_grad_enabled():
            return torch_checkpoint(self._forward, *args, use_reentrant=False)
        return self._forward(*args)

    def _forward(self, x, context=None, num_frames=1, attn1_alpha=0.0, source=None,
                 attn2_kwargs=None, return_attn2_input=False):
        x = rearrange(x, "(b f) l c -> b (f l) c", f=num_frames).contiguous()
        if source is not None and attn1_alpha:
            source = self.norm1(rearrange(source, "(b f) l c -> b (f l) c", f=num_frames))
        x = self.attn1(
            self.norm1(x), context=context if self.disable_self_attn else None,
            source=source, attn_alpha=attn1_alpha,
        ) + x
        x = rearrange(x, "b (f l) c -> (b f) l c", f=num_frames).contiguous()
        # Reuse the normalized source features after the attn1 residual.
        attn2_input = self.norm2(x)
        x = self.attn2(attn2_input, context=context, **(attn2_kwargs or {})) + x
        x = self.ff(self.norm3(x)) + x
        return (x, attn2_input) if return_attn2_input else x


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

    def forward(self, x, context=None, num_frames=1, attn1_alpha=0.0, attn2_image_alpha=0.0):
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
            if (attn1_alpha and not block.disable_self_attn) or attn2_image_alpha:
                if b % (2 * num_frames):
                    raise ValueError("Attention transfer expects a paired [sources, targets] U-Net batch")
                source, target = x.chunk(2)
                src_ctx, tgt_ctx = context[i].chunk(2) if context[i] is not None else (None, None)

                attn2_kwargs = None
                if attn2_image_alpha:
                    next_source, source_attn2 = block(
                        source, context=src_ctx, num_frames=num_frames,
                        return_attn2_input=True,
                    )
                    attn2_kwargs = dict(
                        source=source_attn2,
                        source_context=src_ctx,
                        ip_attn_alpha=attn2_image_alpha,
                    )
                else:
                    next_source = block(source, context=src_ctx, num_frames=num_frames)

                target = block(
                    target, context=tgt_ctx, num_frames=num_frames,
                    source=source, attn1_alpha=attn1_alpha,
                    attn2_kwargs=attn2_kwargs,
                )
                x = torch.cat((next_source, target))
            else:
                x = block(x, context=context[i], num_frames=num_frames)
        if self.use_linear:
            x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w).contiguous()
        if not self.use_linear:
            x = self.proj_out(x)
        return x + x_in
