"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/accuracy.png."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MARGIN = 1.0          # equivalence margin in percentage points (pre-registered)
ALPHA = 0.05
PAIRS = [("dense+tropical", "dense"), ("dense+tropical", "dense+dense")]   # confirmatory family (Holm), treatment first
ABLATION = [("dense+tropical_gate", "dense"), ("dense+tropical_gate", "dense+dense"), ("dense+dense", "dense")]   # exploratory, uncorrected
BASE = "baseline"


def load(arm, key="acc"):
    return np.array([json.loads(p.read_text())[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def compare(a, b):
    """a = treatment, b = baseline; difference in accuracy points (a - b), Welch."""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tcrit = stats.t.ppf(1 - ALPHA / 2, df)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_lo = stats.t.sf((diff + MARGIN) / se, df)       # H0: diff <= -margin
    p_hi = stats.t.cdf((diff - MARGIN) / se, df)      # H0: diff >= +margin
    return {"diff_pp": diff, "ci95": [diff - tcrit * se, diff + tcrit * se], "welch_t": diff / se, "df": df,
            "p_raw": p, "cohens_d": diff / sp, "p_tost": max(p_lo, p_hi),
            "equivalent_within_margin": bool(max(p_lo, p_hi) < ALPHA)}


def main():
    arms = sorted({p.name.split("_seed")[0] for p in (RES / "final").glob("*_seed*.json")})
    acc = {a: load(a) for a in arms}
    summary = {"margin_pp": MARGIN, "alpha": ALPHA, "arms": {}, "comparisons": {}}
    for a, x in acc.items():
        n = len(x)
        h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        secs = load(a, "train_seconds")
        summary["arms"][a] = {"n": n, "mean": x.mean(), "std": x.std(ddof=1), "ci95": [x.mean() - h, x.mean() + h],
                              "min": x.min(), "max": x.max(), "train_seconds_mean": secs.mean(),
                              "diverged": int(load(a, "diverged").sum())}
    # two confirmatory families, one Holm each: wide head (width 256, as v1) and narrow head (width 16, capacity-limited, r2)
    wide = [(t, b) for t, b in PAIRS if t in acc and b in acc]
    narrow = [(f"{t}@w16", f"{b}@w16") for t, b in PAIRS if f"{t}@w16" in acc and f"{b}@w16" in acc]
    res, comps = {}, []
    for fam in (wide, narrow):
        names = [f"{t}_vs_{b}" for t, b in fam]
        for (t, b), n in zip(fam, names):
            res[n] = compare(acc[t], acc[b])
        if names:
            for n, p in zip(names, holm(np.array([res[n]["p_raw"] for n in names]))):
                res[n]["p_holm"] = p
        comps += names
    summary["comparisons"] = res
    expl = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in ABLATION if t in acc and b in acc}
    summary["exploratory"] = expl

    # tuning summary
    tune = {}
    for a in arms:
        t = [json.loads(p.read_text()) for p in (RES / "tune").glob(f"{a}_trial*.json")]
        tune[a] = {"trials": len(t), "best_val": max(x["acc"] for x in t), "diverged": sum(x["diverged"] for x in t),
                   "median_val": float(np.median([x["acc"] for x in t]))}
    summary["tuning"] = tune
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    lines = ["| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |", "|---|---|---|---|---|---|---|"]
    for a, s in summary["arms"].items():
        lines.append(f"| {a} | {s['n']} | {s['mean']:.2f} ± {s['std']:.2f} | [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] | "
                     f"{s['train_seconds_mean']:.0f} | {s['diverged']} | {tune[a]['best_val']:.2f} / {tune[a]['median_val']:.2f} |")
    lines += ["", f"Treatment minus baseline (accuracy points; Welch; Holm within each family of 2 (width 256; width 16); TOST margin ±{MARGIN} pp)", "",
              "| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |", "|---|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        lines.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | "
                     f"{r['p_raw']:.4f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {'yes' if r['equivalent_within_margin'] else 'no'} |")
    lines += ["", "Exploratory / ablation comparisons (uncorrected)", "",
              "| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |", "|---|---|---|---|---|---|---|"]
    for c, r in expl.items():
        lines.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | "
                     f"{r['p_raw']:.4f} | {r['p_tost']:.4f} | {'yes' if r['equivalent_within_margin'] else 'no'} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.boxplot([acc[a] for a in acc], tick_labels=list(acc))
    for i, a in enumerate(acc, 1):
        ax.scatter(np.full(len(acc[a]), i) + np.linspace(-.1, .1, len(acc[a])), acc[a], s=10, zorder=3)
    ax.set_ylabel("CIFAR-10 test accuracy (%)")
    fig.tight_layout(); fig.savefig(RES / "accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
