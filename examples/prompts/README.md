# Example prompts

- `showcase.tsv`: landscapes, architecture, animals and macro scenes, taken verbatim from the papers
  and project pages of CineScale, FreeSwim, TRACE and PixelWizard (source noted per prompt).
- `freeswim_teaser.tsv`: the 11 prompts of FreeSwim's teaser (FreeSwim, arXiv 2511.14712, appendix
  Figure 1).

Columns: `id`, then the source and notes, and the prompt last. Run one with, for example:

```bash
source scripts/lib.sh
set_cache_flags wan_t2v ours
export WAN_STAGE2_PROMPT="high quality, highly detailed, sharp focus, natural textures"
run_one wan_t2v 2k "$(awk -F'\t' '$1=="forest_creek"{print $NF}' examples/prompts/showcase.tsv)" 4 work/runs/forest_creek
```
