"""flash-attn-free attention for Wan2.1, for GPUs without a flash-attn wheel (e.g. Blackwell).

Wan's own fallback (`wan.modules.attention.attention`) ignores `q_lens`/`k_lens`, but the
cross-attention relies on `k_lens` to mask the zero-padded T5 tokens (text_len=512). Dropping that
mask silently changes every prediction, so this replacement keeps it: a boolean key-padding mask
when some key is padded, and no mask (so PyTorch can pick its flash kernel) when none is.

    import sdpa_fallback; sdpa_fallback.install()   # no-op when flash-attn is importable
"""

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def sdpa_flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None,
                         q_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
                         dtype=torch.bfloat16, version=None):
    """Same contract as wan.modules.attention.flash_attention: q/k/v are [B, L, N, D]."""
    assert window_size == (-1, -1), "windowed attention is not supported by the fallback"
    out_dtype = q.dtype
    B, Lq, N, D = q.shape
    Lk = k.shape[1]
    if q_scale is not None:
        q = q * q_scale
    q = q.transpose(1, 2).to(dtype)
    k = k.transpose(1, 2).to(dtype)
    v = v.transpose(1, 2).to(dtype)
    mask = None
    if k_lens is not None and bool((k_lens < Lk).any()):
        ar = torch.arange(Lk, device=q.device)
        mask = (ar[None, :] < k_lens.to(q.device)[:, None]).view(B, 1, 1, Lk)
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p,
                                       is_causal=causal, scale=softmax_scale)
    x = x.transpose(1, 2).contiguous()
    if q_lens is not None and bool((q_lens < Lq).any()):
        # flash-attn's varlen path leaves padded query rows at zero
        ar = torch.arange(Lq, device=q.device)
        x = x * (ar[None, :] < q_lens.to(q.device)[:, None]).view(B, Lq, 1, 1)
    return x.to(out_dtype)


def install():
    import wan.modules.attention as wa
    if wa.FLASH_ATTN_2_AVAILABLE or wa.FLASH_ATTN_3_AVAILABLE:
        return False
    import wan.modules.model as wm
    wa.flash_attention = sdpa_flash_attention
    wm.flash_attention = sdpa_flash_attention
    logger.info("flash-attn not available: Wan attention runs on torch SDPA (key-padding mask kept)")
    return True
