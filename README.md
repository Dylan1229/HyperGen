# HyperGen

**Empowering Ultra-high-resolution Video Generation Framework with Sketch-Tile Collaboration**
(PPoPP 2027)

[Paper (arXiv preprint)](https://arxiv.org/abs/2508.17756) ·
[Paper artifact (PPoPP '27 AE)](https://github.com/Dylan1229/PPoPP-27-AE-HyperGen)

HyperGen generates 2K and 4K video with pretrained 720p video diffusion models, with no retraining.
The unmodified model first sketches the video at 720p; HyperGen then refines the sketch at the target
resolution tile by tile, where every tile is a native-size problem the model already knows how to
solve. Three mechanisms make this fast:

- an **adaptive region-aware cache** that skips work which barely changes between denoising steps;
- **communication-minimized tile parallelism** across GPUs;
- **cache-guided workload rebalancing**, which removes the idle time the cache leaves behind.

Supported backbones: CogVideoX-1.5 5B (I2V), HunyuanVideo-I2V 13B, Wan2.1 I2V and T2V 14B.

> The arXiv preprint is an earlier version of this work, titled *SuperGen*.

## Requirements

- Linux x86-64, NVIDIA GPUs with 80 GB (we use H100 80 GB): one GPU is enough for a video; a
  single node with up to 8 GPUs uses tile parallelism.
- An NVIDIA driver that supports CUDA 12.4, `git`, `curl`, `ffmpeg`.
- Disk: ~35 GB of weights per small backbone, ~65 GB for Wan2.1 14B; environments ~30 GB.

Python environments are managed by [uv](https://docs.astral.sh/uv/) (installed if needed). Every
path is configurable through environment variables in `scripts/config.sh`, e.g.
`CKPT_ROOT=/mnt/ckpts ENV_ROOT=/mnt/envs WORK=/mnt/work`; `GPU_LIST=0,1,2,3` restricts the GPUs.

**Google Cloud Deep Learning VM images** set multi-node NCCL variables in a login shell that break
single-node runs. Clear them first:

```bash
for v in $(compgen -e | grep '^NCCL_'); do unset "$v"; done
export LD_LIBRARY_PATH="$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v /usr/local/gib | paste -sd:)"
```

## Install

```bash
git clone https://github.com/Dylan1229/HyperGen.git && cd HyperGen
bash env/setup_envs.sh wan cogvideo metrics vbench   # pick the backbones you need (~10 min)
bash env/download_models.sh wan_t2v cog              # weights from Hugging Face
bash scripts/check.sh                                # what is installed, and what can run
```

`env/setup_envs.sh` with no arguments builds every environment (CogVideoX, HunyuanVideo, Wan2.1,
VBench, metrics); `env/download_models.sh` takes `cog hunyuan wan_i2v wan_t2v`. Exact package
versions are pinned in `env/requirements/`, and upstream code at the commits in `env/repos.txt`.

## Generate a video

```bash
source scripts/lib.sh
set_cache_flags wan_t2v ours        # the region-aware cache at Wan T2V's operating point
export WAN_STAGE2_PROMPT="high quality, highly detailed, sharp focus, natural textures"
run_one wan_t2v 4k "A whimsical portrait of a fairy with luminescent wings, captured beneath a moonlit garden" \
        4 work/runs/fairy_4k
echo "video: $RUN_VIDEO"
```

`run_one <backbone> <res> <prompt> <n_gpus> <outdir>` runs Stage 1 at 720p and Stage 2 at the target
resolution, and writes the exact command to `<outdir>/cmd.sh` (it runs on its own, so you can copy
and edit it) and the log to `<outdir>/run_log.log`.

| Argument | Values |
|---|---|
| backbone | `wan_t2v`, `wan_i2v` (Wan2.1 14B), `cog` (CogVideoX-1.5 5B I2V), `hunyuan` (HunyuanVideo-I2V 13B) |
| res | `720p`, `2k` (2560 × 1440, 4 tiles), `4k` (3840 × 2160, 9 tiles) |
| n_gpus | 1–8; tiles are spread over the first n GPUs of `$GPU_LIST` |
| cache (`set_cache_flags <backbone> <mode>`) | `nocache`, `ours`, `ours:<threshold>`, `plain`, `teacache:<threshold>` (CogVideoX) |
| options | `ENABLE_REDISTRIBUTE=1` turns on cache-guided rebalancing; `TILE_SIZE=HxW` sets the latent tile size |

**Recommended for new videos (Wan2.1 T2V):** set `WAN_STAGE2_PROMPT` to a detail-only prompt, as
above. Stage 2 then adds detail without re-describing the scene to every tile, which stops tiles from
inventing their own copies of the scene's objects (for example, extra small airplanes around the one
airplane in the sketch), at no extra cost. Leave it unset to reproduce the paper's numbers.

Image-to-video backbones take their conditioning image from `<DATA>/inputs/<res dir>/<prompt>.jpg`;
see [`docs/REUSE.md`](docs/REUSE.md) for your own images, other resolutions and tile layouts, the cache
threshold, and adding a backbone. Example prompts are in [`examples/prompts/`](examples/prompts/).

## Reproduce the paper

Every evaluation table and figure has a runner; each takes `--quick` (one backbone and prompt, the
smallest configuration that exercises the experiment) or `--full` (the paper's configuration):

| Paper | Runner |
|---|---|
| Table 3: VBench quality at 720p / 2K / 4K, w/o and w/ cache | `scripts/run_table3.sh` |
| Table 3: CineScale and FreeSwim on the same backbone | `scripts/run_table3_baselines.sh` (needs `env/setup_envs.sh cinescale freeswim`) |
| Table 4: Stage-2 speedup from the cache and retention vs. no cache | `scripts/run_table4.sh` |
| Table 5: HyperGen's cache vs. TeaCache | `scripts/run_table5.sh` |
| Figure 11: end-to-end latency | `scripts/run_fig11.sh` |
| Figure 12: Stage-2 latency as each mechanism is added | `scripts/run_fig12.sh` |
| Figure 13: scaling with the GPU count | `scripts/run_fig13.sh` |
| Figure 14: cache-guided workload rebalancing | `scripts/run_fig14.sh` |

```bash
bash scripts/getting_started.sh                 # check + one measured experiment (CogVideoX, ~15 min)
bash scripts/run_all.sh --quick                 # every experiment, reduced (~3 h on 8 GPUs)
bash plots/make_all.sh --results results/ae     # tables and figures from your runs
bash plots/make_all.sh                          # ... or from the paper's measurements, no GPU needed
```

Runners resume (finished runs are skipped) and keep every run's command and log under `work/runs/`.
The paper's raw measurements are in `results/paper/`. The evaluated PPoPP '27 artifact, with
expected outputs and acceptable variation, is
[PPoPP-27-AE-HyperGen](https://github.com/Dylan1229/PPoPP-27-AE-HyperGen).

## Changes since the paper artifact

- **Multi-GPU cache fix (Wan2.1).** With the cache on and tiles spread over several GPUs, each GPU
  kept its own copy of the cache's history and reused stale residuals on the strip each tile gains
  from its neighbour when the grid shifts, which left ~80 px bands of blocky texture near tile
  boundaries. The history is now synchronised across GPUs every step; 4-GPU output is identical to
  1-GPU output, for ~7.5% more Stage-2 time (`HG_CACHE_SYNC=0` restores the old behaviour).
- **Stage-2 options (Wan2.1 T2V, `hypergen/WanI2V/pipeline_t2v.py`):** `--stage2_prompt`,
  `--stage2_guidance`, `--stage2_late_switch`; overlapping feathered tiles (`--tiling overlap`,
  `--overlap_last N`); sketch anchoring (`--anchor_steps`). Defaults reproduce the original behaviour.
- **GPUs without a flash-attn wheel** (e.g. Blackwell): Wan2.1 falls back to PyTorch SDPA, keeping the
  text key-padding mask that Wan's own fallback drops.

## Repository layout

```
hypergen/        the implementation (CogVideoX, HunyuanVideo, Wan2.1 pipelines; tiling, cache, parallelism)
scripts/         config.sh, lib.sh (run_one, set_cache_flags, ...), check.sh, run_table*.sh, run_fig*.sh
eval/            VBench, PSNR / SSIM / LPIPS, latency extraction
plots/           table and figure generators, make_all.sh
results/paper/   the paper's measurements (TSV) and per-video manifests
data/            evaluation prompts and conditioning images
env/             setup_envs.sh, download_models.sh, repos.txt (pinned upstream code), requirements/
baselines/       our drivers for CineScale and FreeSwim (applied to their pinned upstream code)
examples/        example prompts
docs/REUSE.md    adapting HyperGen to new inputs, settings and models
```

## Citation

```bibtex
@inproceedings{ye2027hypergen,
  title     = {HyperGen: Empowering Ultra-high-resolution Video Generation
               Framework with Sketch-Tile Collaboration},
  author    = {Ye, Fanjiang and Zhao, Zepeng and Mu, Yi and Shen, Jucheng and
               Li, Renjie and Wang, Kaijian and Agarwal, Saurabh and Lee, Myungjin and
               Cao, Triston and Akella, Aditya and Krishnamurthy, Arvind and
               Ng, T. S. Eugene and Tu, Zhengzhong and Wang, Yuke},
  booktitle = {Proceedings of the 32nd ACM SIGPLAN Annual Symposium on
               Principles and Practice of Parallel Programming (PPoPP '27)},
  year      = {2027}
}

@misc{ye2025supergen,
  title         = {SuperGen: An Efficient Ultra-high-resolution Video Generation
                   System with Sketching and Tiling},
  author        = {Ye, Fanjiang and Zhao, Zepeng and Mu, Yi and Shen, Jucheng and
                   Li, Renjie and Wang, Kaijian and Agarwal, Saurabh and Lee, Myungjin and
                   Cao, Triston and Akella, Aditya and Krishnamurthy, Arvind and
                   Ng, T. S. Eugene and Tu, Zhengzhong and Wang, Yuke},
  year          = {2025},
  eprint        = {2508.17756},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2508.17756}
}
```

## License

Apache-2.0 (`LICENSE`), except parts derived from third-party code, which keep their licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model weights are downloaded from their
publishers and are not redistributed.
