# What vLLM sleep mode actually costs in TRL GRPO training — and the bug we found measuring it

Benchmark + bug reproduction for `vllm_enable_sleep_mode` in
[TRL](https://github.com/huggingface/trl) colocate-mode GRPO.

## TL;DR

1. **Correctly-functioning sleep mode costs ~137 ms/step (+12%)** on a
   Qwen2.5-1.5B GRPO run, in exchange for ~12.5 GiB of peak VRAM headroom
   (~20 GiB released during each optimizer step).
2. **Stock TRL v1.9.0 measures at 648 ms/step (+56%) instead — because of
   an open bug.** With `vllm_enable_sleep_mode=True`, a no-argument
   `collective_rpc("reload_weights")` in the generate path reloads the
   **original checkpoint** via vLLM's model loader every step, overwriting
   the freshly synchronized policy. Training silently optimizes against a
   model that never updates. This reproduces
   [huggingface/trl#5312](https://github.com/huggingface/trl/issues/5312)
   on **CUDA** with a stock release — not only on Ascend NPU as previously
   suggested.
3. **[PR #5313](https://github.com/huggingface/trl/pull/5313) fixes both**:
   applied locally, trainer↔vLLM logprob divergence returns to the
   no-sleep control exactly (token-identical trajectories), and the
   per-step overhead drops 4.7× (1.806 s → 1.295 s vs a 1.158 s no-sleep
   baseline).

## The three-way ablation (lr 1e-4, 100× normal update size)

| arm | trainer↔vLLM logp divergence, steps 3–8 | `importance_sampling_ratio/min` | step time (lr 1e-6, n=3) |
|---|---|---|---|
| sleep OFF, v1.9.0 | 0.015–0.027, bounded | healthy (0.23–0.63) | 1.158 ± 0.014 s |
| sleep ON, v1.9.0 | 0.20 → 0.65 → 1.62 → 2.03, exploding | **collapses to 0.0** | 1.806 ± 0.039 s |
| sleep ON + **PR #5313** | 0.015–0.027 — identical to OFF | healthy | **1.295 ± 0.002 s** |

The bug is invisible at lr 1e-6 (divergence stays ~0.01–0.02), which is
what makes it dangerous: at realistic learning rates nothing looks wrong
in short-horizon metrics while the rollout policy stays frozen at the
checkpoint.

Why the divergence detector works: TRL logs
`sampling/sampling_logp_difference` — the gap between the trainer's
recomputed logprobs and the ones vLLM returned at sampling time. If
weights sync correctly, the gap stays near numerical noise regardless of
learning rate (see the OFF control). If vLLM's weights roll back to the
checkpoint every step, the gap grows with cumulative training distance.

## Timing methodology

- Model: Qwen/Qwen2.5-1.5B-Instruct (bf16) · Task: GSM8K with a
  verifiable correctness reward (+ small format reward)
- GRPO: 8 generations/prompt, 256-token completions, batch 8,
  `vllm_gpu_memory_utilization=0.25`, colocate mode, single GPU
- 20 steps/run, step 1 discarded (CUDA-graph capture); **3 runs per arm**,
  run order alternated once; the unit of replication is a run, not a step
- VRAM sampled at 10 Hz via `nvidia-smi` (see the sawtooth in
  `logs/vram_sleep.csv`: ~20.2 GiB released and re-acquired once per step)
- Stack: trl 1.9.0 · vllm 0.25.1 · torch 2.11.0+cu130 · CUDA driver 595 ·
  NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GB)
- Runs are seed-deterministic: logged sampling metrics reproduce exactly
  across days; only wall-clock varies

| mode | s/step (mean ± cross-run SD, n=3) | completion tokens/run | completion tok/s |
|---|---:|---:|---:|
| sleep OFF | 1.158 ± 0.014 | 34,950 | ~1,590 |
| sleep ON (v1.9.0, buggy) | 1.806 ± 0.039 | 34,080 | ~995 |
| sleep ON (#5313 applied) | 1.295 ± 0.002 | 34,950 | ~1,420 |

Note the patched arm generates the exact same tokens as the OFF arm
(sync is correct, trajectories identical), so that comparison has no
token-count confound. The buggy arm generated 2.5% fewer tokens while
taking 56% longer, so generation volume cannot explain its slowdown.

## Also worth knowing

- `vllm_enable_sleep_mode` **defaults to False** — colocate mode does not
  sleep unless you ask.
- TRL implements the flag as vLLM **sleep level 2** (discard weights + KV)
  — not the level-1 "offload to CPU RAM" its docs currently describe.
  Level 2 is the right choice for RL (the weights are stale after every
  step anyway); the docs just describe a different mechanism.
- The sleep level is hardcoded; there is no config knob.

## Limitations

One model size (1.5B), one GPU, single-GPU colocate topology, n=3
runs/arm, new Blackwell/CUDA-13 stack, and an idle co-resident process on
the GPU (constant 22,565 MiB, subtracted from all VRAM figures; 0%
utilization throughout). The performance impact of sleep mode depends on
model size, generated-token count, batch size, vLLM memory allocation,
and hardware. Treat the numbers as one careful data point, not a law.

## Repository layout

```
MEASUREMENTS.md      full working notes, chronological, self-corrections included
scripts/             grpo_gsm8k.py (the training script), vram_trace.sh (10Hz sampler)
logs/                raw training logs for every run + VRAM CSVs
analysis/            the analysis scripts that produced every table above + PR #5313 diff
```

## Reproduce

```bash
pip install trl==1.9.0 vllm==0.25.1 datasets accelerate

# timing arms (lr defaults to 1e-6)
python scripts/grpo_gsm8k.py                    # sleep OFF
SLEEP=1 python scripts/grpo_gsm8k.py            # sleep ON

# bug detector (100x updates)
LR=1e-4 python scripts/grpo_gsm8k.py            # control
LR=1e-4 SLEEP=1 python scripts/grpo_gsm8k.py    # reproduces #5312 on v1.9.0

# VRAM sawtooth, alongside any run
./scripts/vram_trace.sh out.csv
```

Then compare `sampling/sampling_logp_difference/mean` across steps in the
two lr 1e-4 logs.

## Credits

Measurement and analysis were pressure-tested through several external
review rounds that caught real errors — including the headline number
itself, twice. `MEASUREMENTS.md` preserves that history deliberately.
