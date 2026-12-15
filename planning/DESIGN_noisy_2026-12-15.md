# Design: model-ranked CMA-ES for noisy problems (2026-12-15)

Status: **idea with development results, not confirmed.**  The held-out
test of §4 has not been run and nothing is wired into the library.
Numbers: DISCOVERY §76.  Code: `benchmarks/noisy_lab/`.

## 1. Why

The expensive track (10…200·d evaluations) had never been measured under
noise; noise was only tested on the cheap track (DISCOVERY §38, §42).
Under noise, the best *evaluated* value is a biased score: it rewards lucky
draws.  The lab therefore scores the true regret of the point the method
**recommends**.

At 100·d evaluations, an evolution strategy ranks λ offspring on single
noisy values and then forgets them.  Everything evaluated nearby also says
something about those offspring.  Panobbgo keeps one archive for all
solvers, so this information is already there.

## 2. The method (`den`)

CMA-ES, with one change in the update step:

1. Draw `virt`·λ offspring, evaluate only λ of them.
2. Fit a Gaussian process to the nearest archive points (at most `nmax`),
   with the noise level fitted by marginal likelihood.
3. Rank **all** offspring by the posterior mean, evaluated ones included,
   and update CMA-ES with that ranking.
4. Recommend the distribution mean.

Two additions:

* **Metric by evidence** (`vw=2`).  Two GPs on the same points: one measures
  distance in the CMA-ES covariance, the other in the average gradient outer
  product (AGOP) of the previous posterior mean, which shrinks directions
  that f does not depend on.  Their posterior means are averaged with
  marginal-likelihood weights.
* **Huber refits** (`rob`).  Values far outside the model's noise band are
  pulled to its edge and the model is refitted.

## 3. What is known already

From a web literature search on 2026-12-15 (by subagents, not a systematic
review).  "a": only the abstract or a listing was read.

| Ingredient | Prior work |
|---|---|
| Smoothing noisy fitness from an archive | Sano & Kita, PPSN 2000 (a); Branke et al., GECCO 2001 (a) |
| Updating CMA-ES with the whole population by model value | lq-CMA-ES, Hansen, GECCO 2019; DTS-CMA-ES, Bajer et al., ECJ 2019 (a); both tested noiseless |
| Surrogate CMA-ES under noise | IPOP-saACM-ES, arXiv:1206.0974: helps under moderate noise, mostly unused under severe noise |
| CMA-ES covariance as kernel metric | ACM-ES, PPSN 2010 |
| AGOP as GP metric | Gedon et al., UAI 2024 (regression); Ghoreishi et al., 2019 (truncated projection in Bayesian optimization) |
| Whole-archive regression in a noise-driven region | CLOP, Coulom 2011 |
| Selection weights averaged over a GP posterior | Krause, PPSN 2022 (a), doi:10.1007/978-3-031-14721-0_21: closest in concept |

* **No match found** for marginal likelihood choosing between the ES metric
  and AGOP, nor for the whole combination under noise.
* **Safe claim, if §4 passes:** a new combination and its evaluation under
  noise.  Not new: surrogate-ranked updates, archive smoothing, AGOP in a GP.
* Read Krause 2022 in full before claiming more.

Competitors that a claim has to face: **BADS** (arXiv:1705.04405, the best
published method near this budget, by its authors' own tests), **RB-PEM**
(arXiv:2606.06555, ICML 2026), **LRA-CMA-ES**, and plain **CMA-ES**, which is
a strong baseline: RB-PEM's probe-and-switch version beats it in only 54 % of
decided pairs.

## 4. The held-out test (fixed before running; not run yet)

* **Candidate:** `den:virt=4;vw=2;rob=3`, `nmax` at its default of 250.
* **Data:** held-out instances 1 and 2 (90 problems), noise seed 100, 100·d.
* **Cells:** Gaussian noise at rho 0.01, 0.1 and 0.5; `t2` and `outlier` at
  rho 0.1.
* **Primary:** candidate − BADS, paired by problem, averaged over the four
  cells with rho ≥ 0.1.  Claim "better than BADS under noise" only if
  mean + 2 SE < 0.
* **Descriptive only:** each cell alone, the rho 0.01 cell, and the other
  methods (`rbpem`, `lra`, `cma`, `den:off=1`, `den:virt=4;vw=1;rob=3`).
* BADS gets help: values scaled by the true noise sd (it assumes about 1),
  and restarts until the budget is used.

```bash
M='bads,den:virt=4;vw=2;rob=3,rbpem,lra,cma,den:off=1,den:virt=4;vw=1;rob=3'
benchmarks/noisy_lab/gocomp.sh --methods "$M" --instances 1,2 --seeds 1 --seed0 100 \
    --kind gauss --rho 0.01,0.1,0.5 --out conf_gauss.json
benchmarks/noisy_lab/gocomp.sh --methods "$M" --instances 1,2 --seeds 1 --seed0 100 \
    --kind t2,outlier --rho 0.1 --out conf_tails.json
```

Two things to know before starting it:

* **The exact candidate was never swept.**  `rob=3` was only measured with
  `nmax=400`.  Check it on instance 0 first.
* **`rbpem` has never been executed**, and it is third-party code.  Read it,
  then try it on instance 0.

If the candidate changes because of these checks or of §5, rewrite this
section **before** touching instances 1 and 2.  They can be used once.

## 5. Next ideas, best first

1. **Let the estimated noise choose the mode.**  The useful settings depend on
   the noise level, in opposite directions (DISCOVERY §76.2):

   | Setting | Little or no noise | rho ≥ 0.1 |
   |---|---|---|
   | virtual offspring (`virt=4`) | large gain | no gain |
   | learning-rate adaptation (`lra=1`) | large loss | gain |
   | doubled population (`pop=2`) | loss | gain, under 2 SE |

   The model already estimates the noise share in the current population
   (`Den.share`, used only by `wide` so far).  Driving learning rate,
   population and `virt` with it is cheap to try.  `lra` and `pop` were only
   measured with `virt=1` and an early version of the code.
2. **Fix the outlier case.**  With one-sided outliers the method only ties
   plain CMA-ES, which ranks and so ignores the size of an error.  Try a
   Student-t or mixture likelihood, or feed the GP ranks.
3. **Use the shared archive.**  The GP can take every solver's points.  This is
   panobbgo's structural advantage, and the lab does not test it.  It also
   settles the integration: a heuristic that reads `Results`.
4. **Cost.**  0.8 s per run with one metric, 1.5 s with two, 13.5 s with `rob=3`
   and `nmax=400` (CMA-ES: 0.02 s).  Fine for expensive functions, but refits
   could update instead of starting over.
5. **Not tried:** an unknown monotone link over a quadratic under noise; a bias
   test (Lepski, lack of fit) that sets the region size; a separability test
   with a calibrated noise level; designs aimed at the minimiser instead of the
   whole model (CLOP reports that simple weighted sampling beat them).

## 6. Lessons for the method of work

* **Control in the same library.**  The first apparent gain at zero noise was
  the difference between `cma` and `cmaes`; `den:off=1` showed it.
* **Help the competitor.**  BADS stopped after about 70 % of the budget in 3 of
  5 checks, and assumes a noise sd near 1.  Without the fixes it looks worse
  than it is.
* **Fresh noise seeds shrink winners.**  The second metric fell from
  -0.10 ± 0.06 to -0.06 ± 0.04 on new seeds.
* **Split by noise level.**  An average over rho 0 and 0.01 hid that the gain
  over BADS came almost only from rho 0.
