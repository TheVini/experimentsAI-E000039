"""Pre-registered analysis: results/windows.json -> results/summary.{json,md}.
Net energy per sample (microjoules) = (mean window power - mean of the two surrounding idle powers) x window seconds / samples.
Confirmatory (family of 5, Holm): for each alternative layer (wht, dense_tern, wht_tern, tropical, dense+tropical), the ratio of the net TRAINING energy per sample to that of the dense head, measured in the same round (paired over the 10 rounds):
one-sided paired t test on log(ratio) of H0 'ratio <= 1.2'. H1 = all five confirmed (Holm-adjusted p < 0.05).
Exploratory (uncorrected): inference ratios, gross energies, samples per second, mean utilization, parameters."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KINDS = ["dense", "wht", "dense_tern", "wht_tern", "tropical", "dense+tropical"]
ALTS = KINDS[1:]
THR = 1.2
ALPHA = 0.05


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    rec = json.loads((RES / "windows.json").read_text(encoding="utf-8"))
    R = rec["rounds"]
    net, gross, sps, util, par = {}, {}, {}, {}, {}
    for key in [f"{k}:{m}" for k in KINDS for m in ("train", "infer")]:
        net[key], gross[key], sps[key], util[key] = [], [], [], []
        for r in R:
            w = r["windows"][key]; idle = float(np.mean(r["idle"]))
            net[key].append((w["mean_power_w"] - idle) * w["seconds"] / w["samples"] * 1e6)
            gross[key].append(w["gross_joules"] / w["samples"] * 1e6); sps[key].append(w["samples"] / w["seconds"]); util[key].append(w["util_pct"])
        par[key] = R[0]["windows"][key]["params"]
        net[key], gross[key], sps[key], util[key] = map(np.array, (net[key], gross[key], sps[key], util[key]))
    out = {"idle_w": float(np.mean([np.mean(r["idle"]) for r in R])), "rounds": len(R), "arms": {}, "confirmatory": {}, "exploratory": {}}
    L = [f"Idle power {out['idle_w']:.1f} W (mean of {2 * len(R)} windows). Net energy per sample in microjoules, mean +- std over {len(R)} rounds.", "",
         "| Arm | Params | Train: net uJ/sample | Train: samples/s | Train: gross uJ/sample | Infer: net uJ/sample | Infer: samples/s | Mean utilization (%) |", "|---|---|---|---|---|---|---|---|"]
    for k in KINDS:
        t, i = f"{k}:train", f"{k}:infer"
        out["arms"][k] = {"params": par[t], "train_net": [float(net[t].mean()), float(net[t].std(ddof=1))], "infer_net": [float(net[i].mean()), float(net[i].std(ddof=1))],
                          "train_sps": float(sps[t].mean()), "infer_sps": float(sps[i].mean()), "train_gross": float(gross[t].mean()), "util": float(np.mean([util[t].mean(), util[i].mean()]))}
        a = out["arms"][k]
        L.append(f"| {k} | {par[t]} | {a['train_net'][0]:.2f} +- {a['train_net'][1]:.2f} | {a['train_sps']:.0f} | {a['train_gross']:.2f} | {a['infer_net'][0]:.3f} +- {a['infer_net'][1]:.3f} | {a['infer_sps']:.0f} | {a['util']:.0f} |")
    res = {}
    for k in ALTS:
        lr = np.log(net[f"{k}:train"] / net["dense:train"]); n = len(lr)
        se = lr.std(ddof=1) / np.sqrt(n); tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
        res[k] = {"ratio": float(np.exp(lr.mean())), "ci95": [float(np.exp(lr.mean() - tcrit * se)), float(np.exp(lr.mean() + tcrit * se))],
                  "p_sup": float(stats.t.sf((lr.mean() - np.log(THR)) / se, n - 1))}
    for k, p in zip(ALTS, holm(np.array([res[k]["p_sup"] for k in ALTS]))):
        res[k]["p_holm"] = float(p); res[k]["confirmed"] = bool(p < ALPHA)
    out["confirmatory"] = res; h1 = all(r["confirmed"] for r in res.values()); out["h1"] = bool(h1)
    L += ["", f"Confirmatory: training net energy per sample, ratio to the dense head (paired over rounds), one-sided test of H0 'ratio <= {THR}', Holm over 5", "",
          "| Alternative | Ratio | 95% CI | p (one-sided) | p (Holm) | Confirmed (> 1.2)? |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {k} | {r['ratio']:.2f} | [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] | {r['p_sup']:.4g} | {r['p_holm']:.4g} | {'yes' if r['confirmed'] else 'no'} |")
    L += ["", "H1 (all five more than 1.2 times the dense head): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory (uncorrected): inference net energy ratio to the dense head", "", "| Alternative | Ratio | 95% CI |", "|---|---|---|"]
    for k in ALTS:
        lr = np.log(net[f"{k}:infer"] / net["dense:infer"]); n = len(lr); se = lr.std(ddof=1) / np.sqrt(n); tcrit = stats.t.ppf(0.975, n - 1)
        out["exploratory"][k] = {"infer_ratio": float(np.exp(lr.mean())), "ci95": [float(np.exp(lr.mean() - tcrit * se)), float(np.exp(lr.mean() + tcrit * se))]}
        e = out["exploratory"][k]; L.append(f"| {k} | {e['infer_ratio']:.2f} | [{e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}] |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
