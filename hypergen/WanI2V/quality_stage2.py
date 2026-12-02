"""Stage-2 variants for the output-quality study (see QUALITY_PLAN.md).

Single-process only (one GPU per run), so that an ablation runs one arm per GPU in parallel.
With every option at its default this reproduces `WanTiledStage2.denoise` (shifted, wrapping
tiles, no anchoring).

Options
-------
tiling="shift"    the original schedule: a fixed grid of win_h x win_w tiles that moves by one
                  step each denoising step and WRAPS around the canvas edges, so the last
                  row/column of tiles glues the opposite edges of the frame together.
tiling="overlap"  a fixed grid of tiles that stays inside the canvas (no wrap) and overlaps its
                  neighbours by at least `overlap` latent units; predictions are blended with a
                  cosine feather over the overlap. Costs more tiles (4K: 4x4 = 16 instead of 9).
overlap_last=N    use "overlap" only for the last N steps and "shift" before (cheaper: the seams
                  that survive are the ones laid down in the last, low-noise steps).
late_switch=N     staged conditioning: steps < N use the given (early) prompt/CFG, steps >= N use
                  arg_c_late / guide_scale_late. Duplicates form in the high-noise steps; detail
                  and shading come from the late ones.
anchor_steps=K    DemoFusion-style skip residual: before each of the first K steps, blend the
                  canvas towards the Stage-1 sketch re-noised to the current sigma, with weight
                  anchor_strength * ((1 + cos(pi * i / K)) / 2) ** anchor_alpha. Keeps the
                  sketch's layout alive for longer than the single re-noise, which is what lets a
                  tile of plain forest invent airplanes.
anchor_mode       "full" blends the whole latent; "lowpass" blends only its low frequencies
                  (average-pool by `anchor_pool`, then upsample), leaving the high-frequency
                  detail the tiles add untouched.
"""

import logging
import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from tiled_stage2 import WanTiledStage2
from utils.tile_utils import SlidingWindowConfig, TiledLatentTensor2D

logger = logging.getLogger(__name__)


def overlap_positions(length: int, win: int, min_overlap: int) -> List[int]:
    """Evenly spaced tile origins covering [0, length) with at least `min_overlap` overlap."""
    if win >= length:
        return [0]
    n = math.ceil((length - min_overlap) / (win - min_overlap))
    n = max(n, 2)
    return [round(k * (length - win) / (n - 1)) for k in range(n)]


def feather_weight(top: int, left: int, h: int, w: int, H: int, W: int,
                   ramp_h: int, ramp_w: int, device) -> torch.Tensor:
    """Cosine ramp on every tile side that is inside the canvas; weight 1 at canvas edges."""
    def ramp(n, r, lo_inside, hi_inside):
        v = torch.ones(n, device=device)
        if r > 0:
            x = (torch.arange(r, device=device, dtype=torch.float32) + 0.5) / r
            up = 0.5 - 0.5 * torch.cos(math.pi * x)
            if lo_inside:
                v[:r] = torch.minimum(v[:r], up)
            if hi_inside:
                v[n - r:] = torch.minimum(v[n - r:], up.flip(0))
        return v
    wy = ramp(h, min(ramp_h, h // 2), top > 0, top + h < H)
    wx = ramp(w, min(ramp_w, w // 2), left > 0, left + w < W)
    return (wy[:, None] * wx[None, :]).clamp_min(1e-3)


class WanQualityStage2(WanTiledStage2):

    def denoise_quality(
        self,
        latent: torch.Tensor,
        timesteps,
        sample_scheduler,
        arg_c: dict,
        arg_null: dict,
        guide_scale: float = 5.0,
        shift_timesteps: Optional[List[int]] = None,
        seed_g=None,
        enable_cache: bool = False,
        cache_thresh: float = 0.09,
        tiling: str = "shift",
        overlap: Tuple[int, int] = (18, 32),
        overlap_last: int = 0,
        anchor_x0: Optional[torch.Tensor] = None,
        anchor_noise: Optional[torch.Tensor] = None,
        anchor_steps: int = 0,
        anchor_alpha: float = 3.0,
        anchor_strength: float = 1.0,
        anchor_mode: str = "full",
        anchor_pool: int = 4,
        late_switch: int = 0,
        arg_c_late: Optional[dict] = None,
        guide_scale_late: Optional[float] = None,
    ) -> torch.Tensor:
        if self.dm is not None:
            raise RuntimeError("quality variants are single-process only; run without torchrun")
        self.wan.model.to(self.device)
        self._param_dtype = getattr(self.wan, "param_dtype", torch.bfloat16)
        autocast_ctx = torch.amp.autocast("cuda", dtype=self._param_dtype)

        C, Fr, H, W = latent.shape
        wcfg = SlidingWindowConfig(H, W, self.loop_step)
        wp = wcfg.get_window_params()
        win_h, win_w = wp["window_size"]
        nwh, nww = wp["num_windows_h"], wp["num_windows_w"]
        step_h, step_w = wp["latent_step_size_h"], wp["latent_step_size_w"]
        n_steps = len(timesteps)
        ov_tops = overlap_positions(H, win_h, overlap[0])
        ov_lefts = overlap_positions(W, win_w, overlap[1])
        # the feather spans the actual overlap between neighbours
        ramp_h = (win_h - (ov_tops[1] - ov_tops[0])) if len(ov_tops) > 1 else 0
        ramp_w = (win_w - (ov_lefts[1] - ov_lefts[0])) if len(ov_lefts) > 1 else 0
        logger.info(f"quality Stage-2: canvas {H}x{W}, tile {win_h}x{win_w}, tiling={tiling}, "
                    f"overlap_last={overlap_last}, overlap grid {len(ov_tops)}x{len(ov_lefts)} "
                    f"(ramp {ramp_h}x{ramp_w}), anchor_steps={anchor_steps} mode={anchor_mode} "
                    f"alpha={anchor_alpha} strength={anchor_strength}")

        if enable_cache and self.cache is None:
            self.setup_cache(torch.Size([1, Fr, C, H, W]), nwh * nww, n_steps,
                             thresh=cache_thresh, dtype=latent.dtype)

        def lowpass(x):  # x: [C, F, H, W]
            k = anchor_pool
            y = F.avg_pool2d(x.permute(1, 0, 2, 3), k, k)
            y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
            return y.permute(1, 0, 2, 3)

        cur = latent.clone()                      # [C, F, H, W]
        shift_h = shift_w = 0
        n_model_calls = 0
        arg_c_early, guide_early = arg_c, guide_scale
        for step_idx, t in enumerate(timesteps):
            # ---- staged conditioning: from step `late_switch` on, use the late prompt/CFG
            if late_switch > 0 and step_idx >= late_switch:
                arg_c = arg_c_late if arg_c_late is not None else arg_c_early
                guide_scale = guide_scale_late if guide_scale_late is not None else guide_early
            # ---- sketch anchoring (skip residual)
            if anchor_x0 is not None and step_idx < anchor_steps:
                c = anchor_strength * ((1 + math.cos(math.pi * step_idx / anchor_steps)) / 2) ** anchor_alpha
                sigma = float(t) / 1000.0
                anchor = (1.0 - sigma) * anchor_x0 + sigma * anchor_noise
                if anchor_mode == "lowpass":
                    cur = cur + c * (lowpass(anchor) - lowpass(cur))
                else:
                    cur = (1 - c) * cur + c * anchor

            use_overlap = tiling == "overlap" or (overlap_last > 0 and step_idx >= n_steps - overlap_last)
            if not use_overlap and shift_timesteps is not None and step_idx in shift_timesteps:
                cyc_h = (win_h // step_h) if step_h else 1
                cyc_w = (win_w // step_w) if step_w else 1
                shift_h = (shift_h + 1) % max(cyc_h, 1)
                shift_w = (shift_w + 1) % max(cyc_w, 1)

            if use_overlap:
                windows = [(tp, tp + win_h, lf, lf + win_w) for tp in ov_tops for lf in ov_lefts]
            else:
                windows = []
                for r in range(nwh):
                    for cc in range(nww):
                        tp = r * win_h + shift_h * step_h
                        lf = cc * win_w + shift_w * step_w
                        windows.append((tp, tp + win_h, lf, lf + win_w))

            canvas = TiledLatentTensor2D(latent_tensor=cur.permute(1, 0, 2, 3).unsqueeze(0).contiguous())
            fused = TiledLatentTensor2D(latent_tensor=torch.zeros_like(canvas.torch_latent))
            wsum = TiledLatentTensor2D(latent_tensor=torch.zeros_like(canvas.torch_latent))
            for tile_idx, window in enumerate(windows):
                top, _, left, _ = window
                tile = canvas.get_window_latent(*window)           # [1, F, C, h, w]
                if self._rope is not None:
                    self._rope.set_tile(0, top // self.patch_size[1], left // self.patch_size[2])
                reuse = False
                cache_ok = enable_cache and self.cache is not None and not use_overlap
                if cache_ok:
                    reuse = self.cache.should_skip(step_idx, tile_idx, tile, window)
                if reuse:
                    out = self.cache.reuse(tile, window)
                else:
                    model_in = [tile.squeeze(0).permute(1, 0, 2, 3).contiguous()]
                    ts = torch.stack([t]).to(self.device)
                    with autocast_ctx, torch.no_grad():
                        pred_c = self.wan.model(model_in, t=ts, **arg_c)[0]
                        pred_u = self.wan.model(model_in, t=ts, **arg_null)[0]
                    n_model_calls += 1
                    pred = pred_u + guide_scale * (pred_c - pred_u)
                    out = pred.permute(1, 0, 2, 3).unsqueeze(0).to(canvas.torch_latent.dtype)
                    if cache_ok:
                        self.cache.record(step_idx, tile_idx, tile, out, window)
                if use_overlap:
                    wgt = feather_weight(top, left, win_h, win_w, H, W, ramp_h, ramp_w, out.device)
                    wgt = wgt.view(1, 1, 1, win_h, win_w).to(out.dtype)
                else:
                    wgt = torch.ones_like(out)
                fused.set_window_latent(fused.get_window_latent(*window) + out * wgt, *window)
                wsum.set_window_latent(wsum.get_window_latent(*window) + wgt.expand_as(out), *window)

            noise_pred = fused.torch_latent / wsum.torch_latent.clamp_min(1e-6)
            npred = noise_pred.squeeze(0).permute(1, 0, 2, 3).unsqueeze(0)
            stepped = sample_scheduler.step(npred, t, cur.unsqueeze(0), return_dict=False,
                                            generator=seed_g)[0]
            cur = stepped.squeeze(0)
            if step_idx % 5 == 0 or step_idx == n_steps - 1:
                logger.info(f"Stage 2 step {step_idx + 1}/{n_steps} ({len(windows)} tiles, "
                            f"{'overlap' if use_overlap else 'shift'})")

        if enable_cache and self.cache is not None:
            self.cache.report()
        logger.info(f"quality Stage-2: {n_model_calls} tile forward passes (x2 for CFG)")
        return cur
