import re
import statistics as st

def parse(path):
    txt = open(path, errors="ignore").read()
    steps = [float(m) for m in re.findall(r"\[timing\] step \d+ wall ([\d.]+)s", txt)][1:]
    logp = [float(m) for m in re.findall(r"sampling_logp_difference/mean.: .([\d.]+)", txt)]
    isr = [float(m) for m in re.findall(r"importance_sampling_ratio/min.: .([\d.e-]+)", txt)]
    cum = [float(m) for m in re.findall(r"num_tokens.: .([\d.e+]+)", txt)]
    return steps, logp, isr, cum

print("=== THREE-WAY ABLATION (lr 1e-4 detector) ===")
for label, f in [("sleep OFF  v1.9.0 ", "grpo_nosleep_lr4.log"),
                 ("sleep ON   v1.9.0 ", "grpo_sleep_lr4.log"),
                 ("sleep ON   #5313  ", "grpo_sleep_patched_lr4.log")]:
    _, lp, isr, _ = parse(f)
    print(f"{label}: logp steps3-8 = {[round(x,3) for x in lp[2:8]]}")
    print(f"{'':18}  logp last3   = {[round(x,3) for x in lp[-3:]]}  "
          f"ISratio-min steps3-8 = {[round(x,3) for x in isr[2:8]]}")

print()
print("=== PATCHED TIMING (sleep ON, lr 1e-6, n=3) ===")
means = []
for r in (1, 2, 3):
    s, _, _, cum = parse(f"grpo_sleep_patched_r{r}.log")
    means.append(st.mean(s))
    print(f"patched r{r}: mean {st.mean(s):.3f}s  total completion tokens {cum[-1]:.0f}")
print(f"patched ON: {st.mean(means):.3f} ± {st.stdev(means):.3f} s")
print(f"vs buggy ON 1.806 ± 0.039 s | vs OFF 1.158 ± 0.014 s")
off = 1.158
tax = st.mean(means) - off
print(f"CORRECTED SLEEP TAX: {1000*tax:.0f} ms/step (+{100*tax/off:.0f}%)")
