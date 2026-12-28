# E000014-r2 — Max-plus layer as a parallel residual branch next to a dense layer (CIFAR-10), revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000014 |
| Techniques | tropical (max-plus) layers, parallel branch, hybrid linear-morphological network |
| References | [1], [2], [3], [4], [5], [6], [7] |
| Pros / cons | + A parallel max-plus branch does not hurt accuracy at width 256 (-0.06 pp vs dense, equivalent within 1.0 pp), as in v1; With a capacity-limited head (width 16) it adds +0.50 pp over the plain dense head (Holm p = 0.0016), still equivalent within the 1.0 pp margin; The matched dense+dense control separates the effect: the max-plus branch is +0.09 pp over it at width 16, so no benefit from the max-plus structure itself / − No gain beyond extra capacity: +0.09 pp over dense+dense at width 16 (CI [-0.18, +0.37]); About 1.3x slower in eager PyTorch at width 256 (89 s against 68 s per run on a shared GPU); A second dense branch at width 256 lowers accuracy by 0.60 pp (v1 -0.03), so the dense+dense control is not neutral and the +0.54 pp over it is partly a weak control; One small CNN trunk on CIFAR-10; max-plus branch with default initialization |
| Potential benefits | Shows that the max-plus operation as such neither helps nor hurts in a hybrid head, and that a capacity-matched dense control is needed before crediting a morphological branch |
| Processing time | 05:19:08 |
| Conclusion | Version 1 is replicated under the stricter protocol (independent tuning draws per arm at 30 epochs, 3 tuning seeds): both width-256 confirmatory comparisons are again equivalent within +-1.0 pp (max-plus branch vs dense -0.06 pp, vs dense+dense +0.54 pp). With a capacity-limited head (width 16) the max-plus branch gains +0.50 pp over the plain dense head but only +0.09 pp over the parameter- and op-matched dense+dense control, so the gain is extra capacity, not the max-plus operation. A second dense branch at width 256 now costs 0.60 pp (v1 -0.03). |
| Concluded on | 2026-12-24 |
| Fields that may benefit | neural network architecture, image classification |
| Relevance at conclusion | 2.18N 1.5 · E 3.5 · R 3 · T 1.25 · A 1 · C 2 |
| Relevance at last commit | 2.18N 1.5 · E 3.5 · R 3 · T 1.25 · A 1 · C 2 |
| DOI (Zenodo) | [10.5281/zenodo.25605908](https://doi.org/10.5281/zenodo.25605908) (all versions); v1.0.1: [10.5281/zenodo.25701641](https://doi.org/10.5281/zenodo.25701641); v1.0.0: [10.5281/zenodo.25605909](https://doi.org/10.5281/zenodo.25605909) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000014](https://huggingface.co/datasets/Vigomba/experimentsAI-E000014) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000014-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.25 to 2.18 (A 1.5 to 1.0). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-24 · ERS at conclusion: 2.18 · ERS at last commit: 2.18 · Total processing time: 05:19:07 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000014, whose results stay unchanged as version 1 · Plan pre-registered by commit `5c25a25` (pushed to `origin/exp/E000014-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000014) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that the CIFAR-10 head (width 256) is not capacity-limited, so the equivalence verdict had little power to detect a benefit of the extra branch, and that all arms picked the same tuning draw (shared draws, one tuning seed, a 15-epoch proxy). This revision keeps the question and the arms and changes the protocol: **independent** draws per arm, tuning as long as the final runs (30 epochs), **3 tuning seeds** (all 12 trials with seed 1000; the best 3 trials per arm re-run with seeds 1001 and 1002; winner by mean validation accuracy), and a **second, capacity-limited family**: the same three confirmatory arms with a narrow head (width 16 instead of 256), where an extra branch has room to matter.

**Replication criterion (decided now):** version 1 is *replicated* if the verdict of both width-256 confirmatory comparisons (`dense+tropical` vs `dense` and vs `dense+dense`) agrees with v1 (both *equivalent* within 1 pp); *not replicated* otherwise. The narrow-head family (separate Holm over 2) is new and is reported as such; it does not enter the criterion but decides what a gain would look like.

## 1. Intention and hypothesis

E000001 replaced dense layers by max-plus (tropical) layers. Literature on hybrid linear-morphological networks suggests that morphological layers help when added to, not substituted for, linear ones [1-3]. This experiment adds the max-plus layer as a **parallel branch** next to each dense head layer (`y = relu(BN(Wx)) + BN(maxplus(x))`) and asks whether it improves on the dense head, controlling for the extra parameters and operations by a second dense branch.

- **H1 (confirmatory family of 2, Holm):** the mean CIFAR-10 test accuracy of the dense + max-plus head differs by at least **1.0 pp** from (i) the plain dense head, (ii) the parameter- and op-matched dense + dense head (two-sided).
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (uncorrected):** gated max-plus branch (A1) vs dense and vs dense + dense; dense + dense vs dense.
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000014-r2` before any tuning or final run (a smoke test may precede it; logged and counted; results unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, per-channel normalization, reflect-pad-4 random crop + flip, on GPU), downloaded on first use (about 163 MB). Tuning uses a 45k/5k split (permutation seed 12345 for tuning seed 1000, 12346 and 12347 for the confirmation seeds); the test set only in final runs.

### 2.2 Models
Shared trunk of E000001-E000013 (conv 64-64-128-128, BatchNorm, ReLU, max-pool after blocks 2-4, global average pooling), a 2-layer head of width 256, a full-precision linear classifier.

| Arm | Each head layer computes |
|---|---|
| `dense` (baseline) | `relu(BN(W x))` |
| `dense+dense` (control) | `relu(BN(W₁ x)) + relu(BN(W₂ x))` |
| `dense+tropical` (treatment) | `relu(BN(W x)) + BN(max_i(x_i + T_ji) + b_j)` |
| `dense+tropical_gate` (A1) | `relu(BN(W x)) + g · BN(maxplus(x))`, `g` a learnable scalar initialised at 0 |

`dense+dense` and `dense+tropical` have identical parameter counts and identical counted operations (2·in·out per branch: multiply + accumulate, or add + compare); the max-plus branch is not differentiated by the mean-field trick, the max routes the gradient to the arg-max edge (as E000001). Operation counts are analytic.

### 2.3 Training and tuning
AdamW, OneCycle (15% warm-up), batch 256, bf16, channels-last. **Equal budget:** 12 random-search trials per arm with **independent** draws (own random stream per arm; v1 shared trial *i*): lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3]; **30 epochs** (same as the final runs; v1 used 15) on the 45k/5k split with seed 1000; the best 3 trials per arm are re-run with tuning seeds 1001 and 1002 (own validation splits); selection by the mean validation accuracy over the 3 seeds. Arms: the four of v1 at width 256, plus `dense@w16`, `dense+dense@w16` and `dense+tropical@w16` (head width 16). Final: 30 epochs, full train set, seeds 0-9, last-epoch test accuracy, best configuration per arm.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run (the max-plus branch is unfused eager PyTorch; time is reported, not interpreted), divergences, tuning spread.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory comparisons (treatment minus baseline): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 2, TOST margin ±1.0 pp. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.6 Reproduce
```bash
cd experiments/E000014-r2-maxplus-parallel-branch
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. CIFAR-10 test accuracy after the last of 30 epochs, 10 seeds per arm, 12 independent tuning trials per arm (best 3 confirmed with 3 tuning seeds), no diverged runs. The `@w16` arms use a head of width 16 instead of 256.

### 3.1 Main result

| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dense | 10 | 89.90 ± 0.20 | [89.75, 90.05] | 68 | 0 | 89.58 / 88.23 |
| dense+dense | 10 | 89.30 ± 0.18 | [89.18, 89.43] | 68 | 0 | 89.36 / 86.39 |
| dense+dense@w16 | 10 | 89.19 ± 0.24 | [89.02, 89.36] | 68 | 0 | 89.00 / 87.49 |
| dense+tropical | 10 | 89.84 ± 0.28 | [89.65, 90.04] | 89 | 0 | 89.60 / 86.63 |
| dense+tropical@w16 | 10 | 89.28 ± 0.33 | [89.05, 89.52] | 69 | 0 | 88.88 / 87.75 |
| dense+tropical_gate | 10 | 89.99 ± 0.25 | [89.81, 90.16] | 89 | 0 | 89.64 / 87.00 |
| dense@w16 | 10 | 88.78 ± 0.18 | [88.65, 88.90] | 66 | 0 | 88.98 / 87.58 |

Treatment minus baseline (accuracy points; Welch; Holm within each family of 2 (width 256; width 16); TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| dense+tropical_vs_dense | -0.06 | [-0.29, +0.17] | -0.24 | 0.6002 | 0.6002 | 0.0000 | yes |
| dense+tropical_vs_dense+dense | +0.54 | [+0.32, +0.76] | +2.33 | 0.0001 | 0.0002 | 0.0002 | yes |
| dense+tropical@w16_vs_dense@w16 | +0.50 | [+0.25, +0.76] | +1.91 | 0.0008 | 0.0016 | 0.0005 | yes |
| dense+tropical@w16_vs_dense+dense@w16 | +0.09 | [-0.18, +0.37] | +0.33 | 0.4708 | 0.4708 | 0.0000 | yes |

**Replication check (pre-registered):** version 1 is *replicated* if both width-256 confirmatory comparisons agree with v1 (both *equivalent* within 1 pp). Here `dense+tropical` vs `dense` (-0.06 pp) and vs `dense+dense` (+0.54 pp) are both *equivalent* (TOST p <= 0.0002), so version 1 is **replicated**. The narrow-head family (width 16) does not enter the criterion.

| Comparison | v1 shift (pp) | r2 shift (pp) | verdict v1 | verdict r2 | agree |
|---|---|---|---|---|---|
| dense+tropical vs dense | -0.16 | -0.06 | equivalent | equivalent | yes |
| dense+tropical vs dense+dense | -0.13 | +0.54 | equivalent | equivalent | yes |

**Capacity-limited family (width 16):** the head is capacity-limited (`dense@w16` 88.78 against 89.90 at width 256, -1.12 pp). The max-plus branch gains +0.50 pp over the plain dense head (95% CI [+0.25, +0.76], Holm p = 0.0016): detectable, but inside the 1.0 pp margin (equivalent). Against the parameter- and op-matched `dense+dense@w16` control the gain is only +0.09 pp (CI [-0.18, +0.37], Holm p = 0.47), so in this setting the max-plus branch helps about as much as any extra branch.

### 3.2 Exploratory (uncorrected)

Exploratory / ablation comparisons (uncorrected)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|
| dense+tropical_gate_vs_dense | +0.09 | [-0.13, +0.30] | +0.38 | 0.4120 | 0.0000 | yes |
| dense+tropical_gate_vs_dense+dense | +0.68 | [+0.48, +0.88] | +3.19 | 0.0000 | 0.0020 | yes |
| dense+dense_vs_dense | -0.60 | [-0.78, -0.42] | -3.12 | 0.0000 | 0.0001 | yes |

- The gated max-plus branch (A1) is +0.09 pp over dense and +0.68 pp over dense+dense at width 256: indistinguishable from the ungated branch.
- Dense+dense (the control) is 0.60 pp below the plain dense head at width 256 (89.30 against 89.90); at width 16 it is 0.41 pp above (89.19 against 88.78, difference computed from the means, not tested).
- Seconds per run at width 256: 68 (dense), 89 (max-plus), about 1.3 times slower as in v1; at width 16 the three arms take 66-69 s, so the slowdown there is not visible on this shared GPU.
- No arm diverged in tuning or final runs.

### 3.3 Negative and unexpected findings
- The v1 neutrality of a second dense branch (-0.03 pp) does not reproduce: the control loses 0.60 pp at width 256 under independent tuning, so part of the +0.54 pp of the max-plus branch over dense+dense is a weak control, not a strong branch.
- The capacity-limited setting that the design added to give the max-plus branch room to matter shows a small gain over the dense head (+0.50 pp) that the matched control explains almost entirely (+0.09 pp).

### 3.4 Threats to validity
- **What the seeds vary.** The 10 final seeds vary initialization, data order and augmentation on the one standard CIFAR-10 train/test split; the intervals describe training randomness, not sampling of the data. The tuning seeds vary the same things.
- **Tuning.** 12 independent trials per arm at the full 30 epochs, but only the best 3 per arm are confirmed with 3 tuning seeds (a screening design chosen to bound the cost). Independent draws let arms land at different tuning quality by chance.
- **Power.** At width 256 the head is not capacity-limited, so equivalence there says little about a benefit; the width-16 family is meant to have room for a gain, but a branch that adds capacity is also confounded with width, which the dense+dense control addresses.
- **Scope.** One small CNN trunk, CIFAR-10, AdamW, a fixed 30-epoch schedule, a max-plus branch with its default (untuned) initialization; conclusions apply to this setting only, not to other datasets, deeper heads or other max-plus designs.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.
- **Results-time caveats.** Seconds per run are from a GPU that was shared for most of the tuning stage; the width-16 family and the dense+dense versus dense contrast at width 16 are exploratory with respect to the replication criterion.

### 3.5 Findings registered
- **F-107 (null):** max-plus branch vs dense -0.06 pp and vs dense+dense +0.54 pp at width 256, both equivalent; supersedes F-038.
- **F-108 (negative):** a second dense branch lowers accuracy by 0.60 pp at width 256 (v1 -0.03); supersedes F-039.
- **F-109 (null):** at width 16 the max-plus branch gains +0.50 pp over dense but +0.09 pp over dense+dense: capacity, not max-plus.

## 4. Paper draft

**Abstract.** Version 1 found a parallel max-plus branch next to each dense head layer equivalent to a dense head and to a matched dense+dense head within 1 pp on CIFAR-10, with a head that was not capacity-limited. With independent tuning draws, three tuning seeds and an added width-16 family, both width-256 comparisons are again equivalent (-0.06 and +0.54 pp); at width 16 the branch gains +0.50 pp over the dense head but +0.09 pp over the matched control.

**Discussion.** The max-plus operation neither hurts nor helps in this head: where there is room for a gain (width 16), a second dense branch does nearly as well. The interpretation depends on the control: at width 256 the dense+dense control lost 0.60 pp under independent tuning, so the max-plus branch looks better against it than against the plain dense head. All differences stay inside the 1.0 pp margin.

**Conclusion.** Add a parallel max-plus branch to a CIFAR-10 head only for reasons other than accuracy; compare any morphological branch with a capacity-matched dense branch before crediting the operation.

## 5. Relevance score

Both dates: 2026-12-24. ERS = **2.18** (N 1.5, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.0, C 2.0). Re-scored on 2026-12-27 (was 2.25): A applicability 1.5 to 1.0.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | Hybrid linear-morphological networks (Fotopoulos et al. 2025), tropical CNN parallel modes and max-plus blocks exist; the 2026-12-24 searches (snippet-level) found no ablation that compares a parallel max-plus branch with a second linear branch at matched parameters and operations, so the contribution is a capacity-matched control rather than a new layer. |
| E evidence | 3.5 | 10 seeds per arm, seven arms in two head widths, 12 independent tuning trials per arm at 30 epochs with 3 tuning seeds, Holm within each family of 2 and TOST margin 1.0 pp; equivalence is confirmed in both width-256 comparisons (-0.06 and +0.54 pp, TOST p <= 0.0002) and replicates version 1; at width 16 the branch gains +0.50 pp over the dense head (d = +1.91) and +0.09 pp over the matched dense+dense control, both equivalent; the control itself loses 0.60 pp at width 256. Limits: one small trunk, one dataset, default max-plus initialization. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 5c25a25), CIFAR-10 from torchvision; about 5.3 h of summed run time on one consumer GPU, mostly alone; one-command script, but not run from a clean clone and not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on a small CNN head. |
| A applicability | 1.0 | Practical conclusion: a parallel max-plus branch in a CIFAR-10 head is safe but gives no benefit beyond adding capacity, and costs about 1.3x more seconds per run in eager PyTorch; directly usable as a reminder to add a capacity-matched control, limit: small head and one dataset. Re-scored on 2026-12-27 from 1.5 to 1.0: the conclusion says the branch is safe but gives no benefit beyond added capacity and costs about 1.3 times more seconds per run, so the practical gain is that of a narrow setting with no gain (anchor 1), like the other null results scored 1.0. |
| C timeliness | 2.0 | Morphological and tropical layers in hybrid networks are an active niche in 2025. |

Search queries: "tropical max-plus layer parallel branch alongside linear layer classification head CIFAR-10 parameter-matched control"; "hybrid linear-morphological neural network ablation extra branch capacity versus second linear branch accuracy".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000012 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 2.5 | 3.0 | 2.43 |
| E000012-r2 | 1.5 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.0 | 2.13 |
| E000013 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 2.5 | 2.30 |
| E000013-r2 | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |
| E000014 | 0.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 2.0 | 1.93 |
| **E000014-r2 (this)** | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 2.18 |

- WARN: R: sentence identical to E000012-r2: "one-command script, but not run from a clean clone and not bit-determi..."  [+1 more previous experiments]
- WARN: T: justification is a near duplicate of E000013-r2 (Jaccard 0.91)

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000014.
