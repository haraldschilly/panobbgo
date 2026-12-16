# Noisy lab

A quick bench for noisy black-box optimization: ask/tell methods on 15 families (the `wide` battery), d = 2, 5, 10,
100·d evaluations, scored by the **true regret of the recommended point**. One sweep takes minutes on 6 cores.

- Idea, prior art, test plan and next steps: [`planning/DESIGN_noisy_2026-12-15.md`](../../planning/DESIGN_noisy_2026-12-15.md)
- Results: `planning/DISCOVERY_2026-09-09.md` §76; all runs in `planning/results/2026-12-15-noisy-lab/runs.csv.gz`
  and, for §76.6, `planning/results/2026-12-16-noisy-lab-reliability/runs.csv.gz`

## Setting

- **Noise:** sd = `rho` × the interquartile range (IQR) of f over the box. Kinds: `gauss`, `t2` (Student t, 2 degrees
  of freedom), `outlier` (Gaussian plus 10 % one-sided gross errors, exponential with mean 20 sd).
- **Score:** log10(true regret of the recommendation / IQR), clipped to [-8, 1], after 25, 50 and 100 % of the budget.
  Lower is better; -0.3 halves the regret.
- **Comparison:** paired per problem against the first method in `--methods`, mean ± one standard error.
- **Instance 0 is for development.  Instances 1 and 2 are held out** for the test in the design document.

## Files

| File | Content |
|---|---|
| `lab.py` | tasks, noise, scoring, command line, report |
| `methods.py` | baselines (`cma`, `lra`, `bads`, `rbpem`, Nevergrad), the method `den`, the rejected `zoom` / `quad` / `read_*` |
| `views.py` | the Gaussian process behind `den`: several metrics averaged by marginal likelihood |
| `capped.sh` | runs a command niced, with at most 6 cores and 8 GB (needs systemd) |
| `go.sh`, `gocomp.sh` | `lab.py` under those caps, in the repo's environment or in the competitors' |

## Running

```bash
uv sync --extra dev --extra baselines
benchmarks/noisy_lab/go.sh --methods 'den:off=1,lra,den:virt=4;vw=2;rob=3' --rho 0.1,0.5 --seeds 2
```

Options follow the method name, as in `den:virt=4;vw=2`. Those of `den`:

| Option | Meaning |
|---|---|
| `off=1` | control: the same CMA-ES on the raw noisy values, no model |
| `virt=k` | update the ES with k·λ offspring ranked by the model, evaluate only λ |
| `vw` | 0: ES metric with the first, simpler GP; 1: ES metric; 2: ES + gradient metric; 3 to 6: see `VIEWS` |
| `rob=k` | up to k Huber refits against gross errors |
| `nmax` | archive points used per fit (default 250) |
| `keep=1` | ablation: evaluated points keep their noisy value, as in DTS-CMA-ES |
| `lra=1`, `pop=k` | learning-rate adaptation; population times k |
| `rmin=r` | evaluate more offspring of the same generation while the step's reliability is below r (needs `vw`, `virt` > 1) |
| `eta=r` | below reliability r, shrink the ES update in proportion (needs `vw`); `what`: 0 mean and covariance, 1 mean, 2 covariance |
| `tr=1` | only record the trace: evaluations, batches per generation, reliability, noise share |

BADS and RB-PEM need their own environment, because they are not dependencies of this project:

```bash
export COMP=/path/to/competitor-venv RBPEM_SRC=/path/to/Depth-over-Fidelity_ICML2026/src
uv venv --python 3.14 "$COMP"
uv pip install --python "$COMP/bin/python" -e . pybads==1.5.1 cma cmaes==0.13.1
benchmarks/noisy_lab/gocomp.sh --methods 'bads,den:virt=4;vw=2;rob=3' --rho 0.1 --seeds 1
```

The `rbpem` wrapper runs third-party code from a clone of `github.com/sichen-wang/Depth-over-Fidelity_ICML2026`.
**It has never been executed here.**
