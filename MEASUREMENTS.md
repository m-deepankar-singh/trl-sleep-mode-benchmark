# Measuring vLLM sleep mode's per-step tax in GRPO training

> **FINAL RESULT (2026-07-26, after three review cycles):** the true cost
> of correctly-functioning sleep mode is **137 ms/step (+12%)** — measured
> with PR #5313 applied (n=3, ±0.002 s, token-identical workload to the
> no-sleep control). The 648 ms (+56%) measured on stock v1.9.0 is
> dominated by **bug #5312**: a no-arg `reload_weights` RPC reloads
> CHECKPOINT weights every step, both corrupting training (vLLM rolls back
> to the original policy) and paying a full weight reload per step. We
> reproduced the bug on CUDA (exploding trainer↔vLLM logp divergence,
> IS-ratio collapse), applied #5313, and verified it restores both
> correctness (divergence identical to control) and speed (4.7× less sleep
> overhead). Read the history below in that light.

_2026-07-25. First measurement run. Hardware: NVIDIA RTX PRO 6000 Blackwell
Server Edition (102GB, sm_120), single GPU. vLLM 0.25.1, TRL 1.9.0,
torch 2.11.0+cu130._

## Why this measurement exists

vLLM sleep mode is documented for RL post-training: in colocate mode the
trainer and the rollout engine share one GPU, so vLLM must release VRAM for
the optimizer step and reclaim it for generation — every step, thousands of
times per run. We did not find a published TRL-specific sleep-mode
benchmark quantifying what that costs.

Note the default: **`GRPOConfig.vllm_enable_sleep_mode = False`**. TRL's
colocate mode does *not* sleep unless you ask it to. So the two
configurations below are both real, supported setups, and the choice between
them is a memory-vs-speed tradeoff nobody has quantified.

## Setup

Identical except for one flag:

- model `Qwen/Qwen2.5-1.5B-Instruct`, bf16
- GSM8K, 512 prompts, verifiable reward (extract `#### <n>`, exact match =
  2.0) plus a 0.2 format reward
- `num_generations=8`, `generation_batch_size=8`,
  `per_device_train_batch_size=8` → 8 completions for 1 prompt per step
- `max_completion_length=256`, `beta=0.01`, `lr=1e-6`, 2 warmup steps
- `use_vllm=True`, `vllm_mode="colocate"`,
  `vllm_gpu_memory_utilization=0.25`
- 20 steps per run; **step 1 discarded** (CUDA graph capture, warmup)
- VRAM sampled from `nvidia-smi` at 10Hz; a co-resident ComfyUI process
  (constant 22,565 MiB) is subtracted throughout

## Results

| | sleep OFF | sleep ON | delta |
|---|---|---|---|
| mean step | **1.174 s** | **1.851 s** | +677 ms (+58%) |
| median step | 1.290 s | 1.950 s | +660 ms |
| step range | 0.51–1.33 s | 1.25–2.05 s | |
| peak VRAM | 63,083 MiB | 50,261 MiB | −12,822 MiB (12.5 GiB) |
| VRAM during stepping | flat (stdev 0) | oscillates | |
| per-step VRAM swing | none | 29,587 ↔ 50,257 MiB (20.2 GiB) | |

**The sleep tax is 677 ms/step, or +58% wall clock, on a 1.5B model.**

**Full protocol (3 runs per arm, run order alternated in r3, per external
review):** OFF 1.158 ± 0.014 s, ON 1.806 ± 0.039 s → **mean tax 648
ms/step (+56%)**; per-run taxes 677/624/643 ms. Token-normalized: OFF
~1590 tokens/s vs ON ~995 tokens/s → **1.6× throughput ratio**, with the
sleep arm generating slightly FEWER tokens (34,080 vs 34,950 per run,
deterministic across runs) — so the confound direction makes the measured
tax a floor. Run order does not matter (r3, ON-first, matches r1/r2).

Freshness check against TRL main (2026-07-26): the docs still say
"offload ... to CPU RAM" and "may slightly impact training speed"; the code
still hardcodes `sleep(level=2)` (vllm_generation.py ~379/488) with no
level knob; fix PR #5313 for issue #5312 is still open. All claims current.

### The sawtooth is real

Steady-state 10Hz samples, sleep ON (MiB, ComfyUI subtracted):

```
50,257 ×5   awake, generating
30,xxx → 33,xxx   transition
29,587 ×3   asleep
→ repeat
```

Period ≈ 2.0 s, matching the 1.85–1.95 s step time: **one tooth per training
step.** The 29,587 MiB floor is the trainer's own resident footprint (weights
+ gradients + Adam states); the ~20.7 GB above it is vLLM's weights and KV
being released and reclaimed 20 times in 37 seconds.

Sleep OFF holds a flat ~63 GB through stepping — no oscillation at all.

## What it means

- **Sleep is not free, and not cheap.** A 58% wall-clock penalty is large.
  For a model this small, keeping vLLM resident is clearly correct if the
  memory fits.
- **It buys 12.8 GB of peak headroom** (and frees 20.7 GB during each
  optimizer step). That is the entire justification: sleep is what lets a
  model fit at all when trainer + rollout engine together exceed the card.
- **Therefore wake latency is a first-class RL training cost**, not an
  inference nicety. Halving the 677 ms would cut ~20% off total wall clock
  for a memory-constrained run — precisely the optimization target.
- Absolute cost at this scale is small (2,000 steps → 22.6 extra minutes).
  The economics only get serious at larger models and multi-GPU jobs, where
  weights-transfer time grows with `weights_bytes / PCIe_bandwidth`.

## What TRL's sleep mode actually does (from reading trl 1.9.0 source)

`trl/generation/vllm_generation.py` implements the flag as **`sleep(level=2)`
— weights are DISCARDED, not offloaded to CPU RAM.** Each step:
`wake_up(tags=["weights"])` → `load_weights()` re-pushes the just-updated
policy from the trainer's copy (a same-GPU copy in colocate) → a
`reload_weights` collective RPC (workaround for vLLM #29341) → generate →
sleep again. Level 2 is the *right* engineering choice for RL — the weights
are stale after every optimizer step, so offloading them (level 1) would be
wasted PCIe traffic — but note that TRL's own docs describe the mechanism as
"offload vLLM parameters and cache to CPU RAM," which matches level 1, not
the level-2 code. The sleep level is hardcoded; there is no config knob.

Because `sync_weights()` runs in BOTH configurations (the policy must reach
vLLM every step regardless), the weight-push cost cancels in the A/B. The
677 ms is therefore a fairly clean measure of pure sleep-mode overhead:
weight-arena unmap/remap + reload_weights RPC + KV discard/re-alloc.

**Bug check (TRL issue #5312 — weights not synced with sleep mode on):**
`sampling/sampling_logp_difference/mean` stays bounded at ~0.01–0.02 across
all 20 steps in the sleep-ON run, with no monotonic growth (stale vLLM
weights would make trainer↔vLLM logprob divergence climb steadily).
CAUTION: that was a WEAK detector — and the strong one proved it was
giving false reassurance. **High-LR detector result (lr 1e-4, 100× larger
updates, 2026-07-26): BUG #5312 REPRODUCED on CUDA in release 1.9.0.**

| step | logp divergence, sleep OFF | sleep ON |
|---|---|---|
| 1–2 (warmup, lr≈0) | 0.010, 0.018 | 0.010, 0.018 (identical) |
| 3 | 0.015 | **0.201** |
| 4 | 0.028 | **0.655** |
| 5 | 0.027 | **1.623** |
| 16–20 | 0.03–0.17 | **1.3–2.2** |

The divergence explodes from the first real weight update and grows with
cumulative training distance — vLLM is generating from stale weights.
Matching fingerprint from the issue: `importance_sampling_ratio/min`
collapses to 0.0 from step 3 in the sleep arm (0.23–0.63 in the control).
Implications: (a) the bug affects **CUDA**, not only strict-memory
backends like Ascend NPU as PR #5313's description suggests; (b) it
affects **release 1.9.0**, not only main; (c) at lr 1e-6 the drift is
invisible — which is why the first check "passed" and why this bug is
dangerous: it silently corrupts training at exactly the learning rates
where you can't see it in 20 steps.

**Three-way ablation + corrected timing (PR #5313 applied locally):**

| arm | logp divergence steps 3–8 (lr 1e-4) | IS-ratio min | step time (lr 1e-6, n=3) |
|---|---|---|---|
| sleep OFF, v1.9.0 | 0.015–0.027, bounded | healthy | 1.158 ± 0.014 s |
| sleep ON, v1.9.0 | 0.20 → 0.65 → 1.6 → 2.0 | 0.0 (collapsed) | 1.806 ± 0.039 s |
| sleep ON, **#5313** | 0.015–0.027 — identical to OFF | healthy | **1.295 ± 0.002 s** |

Conclusions:
- **#5313 verified**: divergence and IS ratios restored to control levels;
  the patched sleep arm generates token-identical output to the OFF arm
  (36,600 tokens, same deterministic trajectory) — so the corrected timing
  comparison has zero token confound.
- **True sleep tax: 137 ms/step (+12%)** — not 648 ms. ~79% of the stock
  v1.9.0 "sleep overhead" is the bug's checkpoint reload, not sleep mode.
- Consequence for the docs: TRL's "may slightly impact training speed" is
  a reasonable description of the FIXED path at this scale. The
  quantified-docs case is now "add ~137 ms/+12% once #5313 merges", and
  the pre-fix 648 ms number belongs in the ISSUE as evidence of the bug's
  performance cost, not in the docs.
- Mechanism (per external review, confirmed by the ablation): in vLLM
  0.25.1 a no-argument `collective_rpc("reload_weights")` loads weights
  via the configured model loader — i.e. the ORIGINAL checkpoint —
  overwriting the freshly synced policy immediately before generation.
  Not "stale weights": repeated rollback to checkpoint weights.

**Token-count confound check (added after external review):** the two arms
are NOT token-identical — they match for the first two steps (warmup, lr=0)
then diverge as weight updates introduce numeric differences. Direction of
the confound: the sleep-ON arm generated 2.4% FEWER tokens (35,730 vs
36,600 cumulative) while taking 58% longer, so correcting for generation
volume makes the tax slightly LARGER — the measured number is a floor, not
an inflated estimate. Multi-run protocol reports per-step tokens.

## Honest limitations

1. One model size (1.5B), one GPU, n=19 steps per arm. Directional, not
   definitive.
2. The 677 ms is the aggregate sleep-mode overhead per step (unmap/remap +
   RPC + KV re-alloc); this run does not decompose those components.
3. ComfyUI was co-resident at 0% utilization. It should not affect timing,
   but the GPU was not exclusively ours.
4. Blackwell + CUDA 13 is a new stack; FlashInfer autotuning and a 58s full
   CUDA-graph capture happened once at startup and are excluded from step
   timings.
5. Sleep level was not varied (level 1 vs 2 untested here).

## Next measurements worth running

1. **Decompose the 677 ms** — instrument sleep vs wake vs resync separately.
2. **Scale the model** — 7B and 14B, to get the tax-vs-weights curve and
   test the `weights/PCIe + mapped_VRAM × 45ms/GB` model against RL steps.
3. **Sleep level 1 vs 2** — level 2 discards weights entirely; likely much
   worse per step but frees more.
4. **Longer completions** — at 256 tokens, generation is short relative to
   the fixed sleep cost; at 2k+ the tax should amortize down sharply.
5. **Rollout on spot capacity** — rollout holds no optimizer state, so it is
   interruptible; measure whether a reclamation mid-run is survivable.

## Reproduce

```bash
~/rlvenv/bin/python grpo_gsm8k.py            # sleep OFF (baseline)
SLEEP=1 ~/rlvenv/bin/python grpo_gsm8k.py    # sleep ON
./vram_trace.sh out.csv                       # 10Hz VRAM, run alongside
```

Scripts: `rl/grpo_gsm8k.py`, `rl/vram_trace.sh`.
