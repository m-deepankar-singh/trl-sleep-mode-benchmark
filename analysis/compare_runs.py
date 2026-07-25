import re
import statistics as st

def steps(path):
    txt = open(path, errors="ignore").read()
    v = [float(m) for m in re.findall(r"\[timing\] step \d+ wall ([\d.]+)s", txt)]
    return v[1:]  # drop warmup step

def logp(path):
    txt = open(path, errors="ignore").read()
    return [float(m) for m in
            re.findall(r"sampling_logp_difference/mean.: .([\d.]+)", txt)]

runs = {"r1 OFF": "grpo_nosleep.log", "r1 ON ": "grpo_sleep.log",
        "r2 OFF": "grpo_nosleep_r2.log", "r2 ON ": "grpo_sleep_r2.log"}
means = {}
for k, f in runs.items():
    s = steps(f)
    means[k] = st.mean(s)
    print(f"{k}: n={len(s)} mean={st.mean(s):.3f}s median={st.median(s):.3f}s "
          f"stdev={st.stdev(s):.3f}")
print()
for day in ("r1", "r2"):
    off, on = means[f"{day} OFF"], means[f"{day} ON "]
    print(f"{day} sleep tax: {1000*(on-off):.0f} ms/step (+{100*(on-off)/off:.0f}%)")
print()
d = logp("grpo_sleep_r2.log")
print(f"r2 sleep-arm logp divergence: first5={d[:5]} last5={d[-5:]} "
      f"(flat = weights syncing)")
