import re
import statistics as st

def parse(path):
    txt = open(path, errors="ignore").read()
    steps = [float(m) for m in re.findall(r"\[timing\] step \d+ wall ([\d.]+)s", txt)][1:]
    cum = [float(m) for m in re.findall(r"num_tokens.: .([\d.e+]+)", txt)]
    toks = [cum[0]] + [b - a for a, b in zip(cum, cum[1:])]
    toks = toks[1:]  # align with steps (drop warmup step)
    logp = [float(m) for m in re.findall(r"sampling_logp_difference/mean.: .([\d.]+)", txt)]
    return steps, toks, logp

print("=== TIMING (3 runs/arm; r3 order was ON-first) ===")
off_means, on_means = [], []
for r in ("", "_r2", "_r3"):
    so, to, _ = parse(f"grpo_nosleep{r}.log")
    ss, ts, _ = parse(f"grpo_sleep{r}.log")
    off_means.append(st.mean(so)); on_means.append(st.mean(ss))
    tps_o = sum(to) / sum(so)
    tps_s = sum(ts) / sum(ss)
    print(f"r{r or '1'}: OFF {st.mean(so):.3f}s ({sum(to):.0f} tok, {tps_o:.0f} tok/s) | "
          f"ON {st.mean(ss):.3f}s ({sum(ts):.0f} tok, {tps_s:.0f} tok/s) | "
          f"tax {1000*(st.mean(ss)-st.mean(so)):.0f}ms (+{100*(st.mean(ss)/st.mean(so)-1):.0f}%) | "
          f"tok/s ratio {tps_o/tps_s:.2f}x")
print(f"\nacross runs: OFF {st.mean(off_means):.3f}±{st.stdev(off_means):.3f}s, "
      f"ON {st.mean(on_means):.3f}±{st.stdev(on_means):.3f}s")
d = st.mean(on_means) - st.mean(off_means)
print(f"mean tax {1000*d:.0f} ms (+{100*d/st.mean(off_means):.0f}%)")

print("\n=== #5312 DETECTOR (lr=1e-4, 100x updates) ===")
for arm in ("nosleep", "sleep"):
    _, _, lp = parse(f"grpo_{arm}_lr4.log")
    if not lp:
        print(f"{arm}: NO DATA"); continue
    half = len(lp) // 2
    print(f"{arm}: first5={[round(x,4) for x in lp[:5]]}")
    print(f"       last5={[round(x,4) for x in lp[-5:]]}")
    print(f"       mean 1st half {st.mean(lp[:half]):.4f} vs 2nd half {st.mean(lp[half:]):.4f}")
