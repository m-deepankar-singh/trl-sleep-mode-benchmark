#!/usr/bin/env python3
"""One GRPO run: teach Qwen2.5-1.5B to do grade-school maths better.

WHAT THIS IS DOING, IN ORDER:
  1. take a maths question from GSM8K
  2. generate N different answers to it with vLLM  (the "rollout")
  3. score each answer: right = 2.0, wrong = 0.0   (the "reward")
  4. nudge weights so the above-average answers get more likely (the "step")
  5. repeat

That is the whole of RL post-training. GRPO's one trick is step 4: instead of
training a second "critic" network to estimate how good an answer should have
been, it just compares each answer to the average of its own group. Group
Relative Policy Optimization = "prefer the better half of what you just wrote."
No critic model means much less GPU memory, which is why GRPO won.

WHY IT'S AN INFRA PROBLEM (the reason we're running this):
  step 2 needs vLLM holding weights + KV cache in VRAM
  step 4 needs gradients + Adam optimizer states in VRAM  (~8x the weights)
Both don't fit. So in colocate mode vLLM is put to SLEEP during step 4 and
WOKEN for step 2 -- every single step, hundreds of times per run. That
sleep/wake cost is a per-step tax, and shrinking it is exactly what slotd
does. Watch it with vram_trace.sh.

Run:
  ~/rlvenv/bin/python grpo_gsm8k.py
"""
import os
import re
import time

from datasets import load_dataset
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # already in the worker's HF cache

# Ask for a fixed output shape so a regex can grade it. Rule-based rewards
# like this ("verifiable rewards") are why maths/code are the standard RL
# testbeds -- no human labels, no reward model, just a checker.
SYSTEM = ("Solve the problem. Think briefly, then give the final numeric "
          "answer on its own last line as: #### <number>")


def extract_number(text: str):
    """Last '#### <number>' wins; fall back to the last number in the text."""
    m = re.findall(r"####\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", text)
    if not m:
        return None
    return m[-1].replace(",", "").rstrip(".")


def build_dataset(n: int):
    """GSM8K ships answers as '...reasoning... #### 42'. Keep the 42."""
    ds = load_dataset("openai/gsm8k", "main", split=f"train[:{n}]")

    def to_chat(row):
        return {
            "prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": row["question"]}],
            "answer": row["answer"].split("####")[-1].strip().replace(",", ""),
        }

    return ds.map(to_chat, remove_columns=ds.column_names)


# ---- rewards: plain Python. This is the entire "R" in RL. ----------------
# Signature: TRL passes `completions` plus every dataset column as a kwarg
# (so `answer` arrives because the dataset has an `answer` column).

def reward_correct(completions, answer, **kwargs):
    """The real objective: did it get the maths right."""
    out = []
    for comp, gold in zip(completions, answer):
        got = extract_number(comp[0]["content"])
        out.append(2.0 if got is not None and got == gold else 0.0)
    return out


def reward_format(completions, **kwargs):
    """Small nudge to keep the gradeable shape. Shaping rewards like this stop
    the model wandering off into un-parseable prose early in training."""
    return [0.2 if "####" in c[0]["content"] else 0.0 for c in completions]


class StepTimer(TrainerCallback):
    """The measurement that matters for us: wall-clock per step. In colocate
    mode each step contains a full vLLM wake + generate + sleep cycle, so this
    number IS the tax we care about shrinking."""

    def on_step_begin(self, args, state, control, **kw):
        self.t0 = time.monotonic()

    def on_step_end(self, args, state, control, **kw):
        dt = time.monotonic() - self.t0
        print(f"[timing] step {state.global_step} wall {dt:.2f}s", flush=True)


def main():
    dataset = build_dataset(512)
    print(f"[data] {len(dataset)} prompts; example gold answer: "
          f"{dataset[0]['answer']}", flush=True)

    cfg = GRPOConfig(
        output_dir=os.path.expanduser("~/rl-out/grpo-qwen1.5b-gsm8k"),
        max_steps=int(os.environ.get("STEPS", "20")),
        # LR env override: 1e-6 for timing runs; 1e-4 as the "big updates"
        # detector for TRL issue #5312 (broken weight sync would make
        # trainer-vs-vLLM logprob divergence explode within a few steps)
        learning_rate=float(os.environ.get("LR", "1e-6")),
        warmup_steps=2,
        beta=0.01,                       # KL leash to the original model
        # --- the group: 8 answers per question, compared against each other
        num_generations=8,
        generation_batch_size=8,
        per_device_train_batch_size=8,
        max_completion_length=256,
        # --- rollout engine. colocate = same GPU as training, so vLLM must
        #     sleep during the optimizer step. This is the whole reason we
        #     care about wake latency.
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.25,  # leave room for grads + a tenant
        # THE KNOB THIS EXPERIMENT EXISTS TO MEASURE. Default is False: vLLM
        # stays resident in VRAM all through the optimizer step, so you pay
        # double-resident weights but no wake. True frees vLLM's VRAM every
        # step and pays a wake instead. SLEEP=1 to compare.
        vllm_enable_sleep_mode=os.environ.get("SLEEP") == "1",
        bf16=True,
        logging_steps=1,
        save_strategy="no",              # no checkpoints for a smoke run
        report_to=[],                    # no external tracking
    )

    trainer = GRPOTrainer(
        model=MODEL,
        args=cfg,
        train_dataset=dataset,
        reward_funcs=[reward_correct, reward_format],
        callbacks=[StepTimer()],
    )
    trainer.train()


main()
