# Predicting the 2026 FIFA World Cup with a Bayesian Hierarchical Poisson Model

**ISyE 6420: Bayesian Statistics, Spring 2026 — Georgia Institute of Technology**

A Bayesian hierarchical model for international football match outcomes, applied to predict all 72 group-stage fixtures of the 2026 FIFA World Cup. Full write-up: [`ISYE6420_Final_Project_UK.pdf`](ISYE6420_Final_Project_UK.pdf)

---

## Overview

Standard sports prediction models (Elo, frequentist regression) return point estimates — who is favored. This model returns a full probability distribution over scorelines, giving calibrated uncertainty for every matchup.

Each team is assigned latent **attack** and **defense strength** parameters drawn from shared population priors. This *partial pooling* lets data-sparse teams borrow statistical strength from the broader population instead of overfitting on a handful of matches.

Key design choices:
- **Likelihood:** Independent Poisson for home and away goals, stacked into a single observation vector
- **Temporal weighting:** Exponential decay with a 1-year half-life, so recent form dominates
- **Parameterization:** Non-centered to avoid funnel geometry and sampler divergences
- **Validation:** PSIS-LOO cross-validation against a no-pooling baseline

---

## Results

The hierarchical model is decisively preferred over no-pooling by PSIS-LOO (ΔELPD = 534, dse = 51 — more than 10 standard errors). The no-pooling model's effective parameter count is nearly twice as large, confirming it overfits individual team estimates.

**Posterior predictive check** — 200 draws from the posterior predictive distribution overlay the observed goal distributions closely across the full 0–7 goal range.

![PPC](ppc.png)

**Team strengths** — posterior mean attack and defense parameters for the top 20 World Cup teams.

![Team Strengths](team_strengths.png)

**Model comparison**

![Model Comparison](model_comparison.png)

One notable call: **Morocco was favored over Brazil (57% vs 16%)** before the tournament. Brazil auto-qualifies and plays fewer competitive fixtures, so their attack estimate shrinks toward the global mean. Morocco has dense AFCON and qualifier data. The model doesn't respect reputations — it respects data. On June 13, Morocco scored first and held Brazil to a 1-1 draw.

---

## Repository Structure

```
.
├── world_cup_bayesian.ipynb   # full model: EDA → fitting → comparison → predictions
├── results.csv                # international football results 1872–2026 (Jurisoö, 2026)
├── report_final.tex           # LaTeX source for the final report
├── ISYE6420_Final_Project_UK.pdf  # compiled report
├── eda.png                    # exploratory data analysis
├── ppc.png                    # posterior predictive check
├── team_strengths.png         # posterior team attack/defense parameters
├── model_comparison.png       # PSIS-LOO comparison plot
└── hier_model.png             # model graph (ArviZ)
```

---

## How to Run

```bash
pip install pymc arviz pandas numpy matplotlib
jupyter notebook world_cup_bayesian.ipynb
```

Run cells in order. Sampling takes ~3–5 minutes per model on a modern laptop (4 chains, 2000 draws + 2000 tuning steps each). Traces are not saved to disk — re-run the notebook to regenerate predictions.

**Note:** `results.csv` is sourced from [martj42/international_results](https://github.com/martj42/international_results), which is updated live. Re-running the notebook after World Cup matches complete will incorporate those results into training data.

---

## Model Specification

```
# Hierarchical model (non-centered parameterization)
mu, home ~ N(0, 1)
mu_α, mu_δ ~ N(0, 1)
σ_α, σ_δ ~ HalfNormal(1)

z_αᵢ, z_δᵢ ~ N(0, 1)        # raw offsets
αᵢ = mu_α + σ_α · z_αᵢ      # attack strength, team i
δᵢ = mu_δ + σ_δ · z_δᵢ      # defense strength, team i

log λₖ = mu + home · 𝟙[home row] + α_attack[k] − δ_defense[k]
yₖ ~ Poisson(λₖ)

# Time decay via pm.Potential
w = 0.5^(days_ago / 365)
```

---

## References

- Dixon, M. J. & Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *JRSS Series C*, 46(2), 265–280.
- Karlis, D. & Ntzoufras, I. (2003). Analysis of sports data by using bivariate Poisson models. *JRSS Series D*, 52(3), 381–393.
- Jurisoö, M. (2026). [International football results from 1872 to present](https://github.com/martj42/international_results).
- Vidakovic, B. (2026). ISyE 6420: Bayesian Statistics, Course Notes. Georgia Institute of Technology.
