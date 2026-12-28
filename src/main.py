"""E000039 energy measurement of the head layers on the GPU (the GPU is used by this process only).

python -m src.main --stage smoke     # 1 short window per (arm, mode), only to check the protocol
python -m src.main --stage measure   # ROUNDS rounds; in every round all (arm, mode) windows in a random order, idle windows at the start and at the end
Power: nvidia-smi power.draw.instant at 10 Hz (sampled by a background reader; the GPU has no energy counter field in nvidia-smi under WSL2).
"""
import argparse, json, subprocess, threading, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from . import runlog
from .model import KINDS, Head

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))
DEV = "cuda"


class PowerReader:
    """Reads 'power.draw.instant, utilization.gpu' lines from nvidia-smi at about 10 Hz; every line is stamped with the time it arrived."""

    def __init__(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw.instant,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True)
        self.samples = []
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()

    def _run(self):
        for line in self.p.stdout:
            try:
                w, u = line.strip().split(",")
                self.samples.append((time.perf_counter(), float(w), float(u)))
            except ValueError:
                pass

    def window(self, t0, t1):
        s = [x for x in list(self.samples) if t0 <= x[0] <= t1]
        return s

    def close(self):
        self.p.terminate()


def energy(samples, t0, t1):
    """Rectangle rule on the stamped samples inside [t0, t1], rescaled to the window length (joules) and the mean utilization (%)."""
    if len(samples) < 5:
        return float("nan"), float("nan"), float("nan")
    t = np.array([x[0] for x in samples]); w = np.array([x[1] for x in samples]); u = np.array([x[2] for x in samples])
    return float(w.mean() * (t1 - t0)), float(w.mean()), float(u.mean())


def make_step(kind, mode, batch):
    torch.manual_seed(0)
    model = Head(kind).to(DEV)
    x = torch.randn(batch, 128, device=DEV)
    y = torch.randint(0, 10, (batch,), device=DEV)
    if mode == "train":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    else:
        model.eval()

        def step():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(x)
    return step, sum(p.numel() for p in model.parameters())


def run_window(pr, step, batch, seconds, warm):
    t_end = time.perf_counter() + warm
    while time.perf_counter() < t_end:
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter(); n = 0
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            step()
        n += 10
    torch.cuda.synchronize(); t1 = time.perf_counter()
    time.sleep(0.25)                       # let the last samples arrive
    return t0, t1, n * batch


def idle_window(pr, seconds):
    torch.cuda.synchronize(); time.sleep(CFG["cooldown_s"])
    t0 = time.perf_counter(); time.sleep(seconds); t1 = time.perf_counter(); time.sleep(0.25)
    return t0, t1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["smoke", "measure"], required=True)
    args = ap.parse_args()
    smoke = args.stage == "smoke"
    secs, warm, rounds = (2.0, 1.0, 1) if smoke else (CFG["window_s"], CFG["warmup_s"], CFG["rounds"])
    batch = CFG["batch"]
    (RES / "windows").mkdir(parents=True, exist_ok=True)
    pr = PowerReader(); time.sleep(1.0)
    items = [(k, m) for k in KINDS for m in ("train", "infer")]
    steps = {}
    for k, m in items:
        steps[(k, m)] = make_step(k, m, batch)
    out = RES / ("smoke.json" if smoke else "windows.json")
    rec = {"batch": batch, "rounds": []}
    for r in range(rounds):
        rng = np.random.default_rng([CFG["order_seed"], r]); order = [items[i] for i in rng.permutation(len(items))]
        row = {"round": r, "order": [f"{k}:{m}" for k, m in order], "idle": [], "windows": {}}
        t0, t1 = idle_window(pr, CFG["idle_s"] if not smoke else 2.0); row["idle"].append(energy(pr.window(t0, t1), t0, t1)[1])
        for k, m in order:
            step, npar = steps[(k, m)]
            time.sleep(CFG["cooldown_s"])
            a, b, ns = run_window(pr, step, batch, secs, warm)
            e, w, u = energy(pr.window(a, b), a, b)
            row["windows"][f"{k}:{m}"] = {"seconds": b - a, "samples": ns, "mean_power_w": w, "gross_joules": e, "util_pct": u, "params": npar}
            print(r, k, m, f"{w:.1f} W {u:.0f}% {ns / (b - a):.0f} samples/s", flush=True)
        t0, t1 = idle_window(pr, CFG["idle_s"] if not smoke else 2.0); row["idle"].append(energy(pr.window(t0, t1), t0, t1)[1])
        rec["rounds"].append(row)
        out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    pr.close()


if __name__ == "__main__":
    info = runlog.start_info(); t = time.time()
    main()
    runlog.write({"name": "energy-run", "duration_s": time.time() - t, **info})
