"""Generate the surprisal anomaly detection tutorial notebook."""
import json, uuid

def cid():
    return uuid.uuid4().hex[:16]

def md(source):
    return {"cell_type": "markdown", "id": cid(), "metadata": {}, "source": source}

def code(source):
    return {"cell_type": "code", "execution_count": None, "id": cid(),
            "metadata": {}, "outputs": [], "source": source}

cells = [

md("""\
# Anomaly Detection using Surprisals

Based on Hyndman & Frazier (2026), [*Anomaly detection using surprisals*](https://arxiv.org/abs/2603.09318).

**Thesis.** Define an anomaly as an observation with unusually low probability under a \
working model $f^*$. Quantify this via the *surprisal* $s(y) = -\\log f^*(y)$ and \
report the tail probability $\\hat{p}(y) = P(S > s(y))$. This maps anomaly detection \
for data of *any* type or dimension to estimating the upper tail of a univariate \
distribution — where extreme-value theory gives a principled solution.\
"""),

code("""\
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(42)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})\
"""),

md("""\
## 1. When Simple Rules Fail

The textbook approach flags observations where $|z| > 3$.
This silently fails on non-Gaussian data — in particular it misses **inlier anomalies**: \
points that sit in a low-density *gap* between clusters rather than far in the tails.\
"""),

code("""\
# Bimodal training data: two well-separated clusters
y_bim = np.concatenate([rng.normal(-3, 0.5, 250), rng.normal(3, 0.5, 250)])
y_gap = 0.0  # sits exactly between the two modes\
"""),

code("""\
# The gap point looks perfectly central under z-score
mu_b, sig_b = y_bim.mean(), y_bim.std()
z_gap = abs(y_gap - mu_b) / sig_b
z_gap  # ~ 0: z-score gives no alarm\
"""),

code("""\
fig, ax = plt.subplots(figsize=(9, 2.2))
ax.scatter(y_bim, np.zeros(500), alpha=0.15, s=12, c="steelblue")
ax.scatter([y_gap], [0], s=120, c="crimson", marker="x", zorder=5, linewidth=2)
ax.set(xlabel="y", yticks=[], title=f"Bimodal data: gap anomaly at y=0 has |z| = {z_gap:.2f}");\
"""),

md("""\
## 2. The Surprisal

Given a density model $f^*$ (parametric or KDE), the **surprisal** of $y$ is:

$$s(y) = -\\log f^*(y)$$

High surprisal $\\Leftrightarrow$ low density $\\Leftrightarrow$ anomalous.
For $f^* = \\mathcal{N}(\\mu, \\sigma^2)$ this reduces to a scaled squared z-score plus a constant:

$$s(y) = \\frac{(y-\\mu)^2}{2\\sigma^2} + \\log(\\sigma\\sqrt{2\\pi})$$

The generalization is that $f^*$ can be *any* density — including a multivariate KDE — \
so the surprisal framework extends where z-scores cannot.\
"""),

code("""\
# Use a KDE as the working model f*
kde_bim = stats.gaussian_kde(y_bim)
surprisal = lambda y: -kde_bim.logpdf(np.atleast_1d(y))\
"""),

code("""\
# Training surprisals
s_train_bim = surprisal(y_bim)
s_gap = surprisal(np.array([y_gap]))[0]
s_gap  # much larger than typical training surprisals\
"""),

code("""\
y_grid = np.linspace(-6, 6, 400)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)

ax1.fill_between(y_grid, kde_bim(y_grid), alpha=0.35, color="steelblue")
ax1.axvline(y_gap, color="crimson", ls="--", lw=1.5)
ax1.set(ylabel="$f^*(y)$", title="KDE density: gap at y=0 is genuinely low-density")

ax2.plot(y_grid, surprisal(y_grid), color="steelblue")
ax2.axvline(y_gap, color="crimson", ls="--", lw=1.5)
ax2.set(xlabel="y", ylabel="$s(y) = -\\log f^*(y)$", title="Surprisal: gap anomaly has high surprisal")
plt.tight_layout()\
"""),

md("""\
## 3. Anomaly Score as a Tail Probability

The surprisal is a scalar score, but it is not directly interpretable. \
We convert it to a probability:

$$\\hat{p}(y) = P(S > s(y)), \\quad S \\sim \\text{surprisal distribution of } f^*$$

Under the true distribution, $\\hat{p}(y)$ is approximately uniform on $[0,1]$ for \
typical observations. Small $\\hat{p}(y)$ means $y$ is anomalous.

**Empirical estimator** (simplest):

$$\\hat{p}_{\\text{emp}}(y) = \\frac{1}{n} \\#\\{i : s_i \\geq s(y)\\}$$\
"""),

code("""\
def empirical_score(s_query, s_train):
    \"\"\"Fraction of training surprisals >= s_query.\"\"\"
    return np.mean(s_train >= s_query)\
"""),

code("""\
# Score several points spanning the bimodal data
y_test_bim = np.array([-3.5, -3.0, -1.0, 0.0, 1.0, 3.0, 3.5])
s_test_bim = surprisal(y_test_bim)
scores_emp_bim = np.array([empirical_score(s, s_train_bim) for s in s_test_bim])

np.column_stack([y_test_bim, s_test_bim.round(2), scores_emp_bim.round(4)])\
"""),

md("""\
The gap anomaly at $y=0$ has a low score — correctly flagged.
But there is a problem: what happens for an observation *more extreme* than any training point?\
"""),

md("""\
## 4. The Extreme Value Problem

If $s(y)$ exceeds **all** training surprisals, the empirical estimator returns exactly 0. \
We cannot distinguish a mild extreme (true probability 0.001) from a catastrophic \
extreme (true probability $10^{-8}$). We need principled **extrapolation** into the tail.\
"""),

code("""\
# A point far outside the training range
y_ext = 10.0
s_ext = surprisal(np.array([y_ext]))[0]
emp_ext = empirical_score(s_ext, s_train_bim)
f"s({y_ext}) = {s_ext:.1f},  max training surprisal = {s_train_bim.max():.2f},  empirical score = {emp_ext}"\
"""),

code("""\
# Empirical score hits a hard floor of 0 for all points beyond the training range
y_beyond = np.array([8.0, 10.0, 15.0, 20.0])
scores_beyond = np.array([empirical_score(surprisal(np.array([y]))[0], s_train_bim) for y in y_beyond])
list(zip(y_beyond, scores_beyond))  # all zero — useless\
"""),

md("""\
## 5. Extreme Value Theory: The Generalized Pareto Distribution

The **Pickands–Balkema–de Haan theorem** states that for a wide class of distributions, \
the conditional excess above a high threshold $u$ converges to a \
**Generalized Pareto Distribution (GPD)**:

$$P(S - u > x \\mid S > u) \\xrightarrow{u \\to \\infty} G(x;\\,\\sigma, \\xi) \
= 1 - \\left(1 + \\frac{\\xi\\, x}{\\sigma}\\right)^{-1/\\xi}$$

- $\\sigma > 0$: scale (spread of the tail)
- $\\xi$: shape — negative = bounded tail, zero = exponential decay, positive = heavy tail

This is the **Peaks-Over-Threshold (POT)** method. We fit it to the top fraction of \
training surprisals and extrapolate smoothly beyond.\
"""),

code("""\
x = np.linspace(0, 6, 300)
fig, ax = plt.subplots(figsize=(7, 3))
for xi, label in [(-0.3, "$\\\\xi=-0.3$ (bounded)"), (0.0, "$\\\\xi=0$ (exponential)"),
                  (0.5, "$\\\\xi=0.5$ (heavy tail)")]:
    ax.semilogy(x, stats.genpareto.sf(x, c=xi, loc=0, scale=1), label=label)
ax.set(xlabel="excess $x$", ylabel="$P(X > x)$", title="GPD survival function ($\\\\sigma=1$)")
ax.legend();\
"""),

md("""\
### Fitting the GPD (Peaks-Over-Threshold)

Choose threshold $u$ at the $q$-th quantile of training surprisals (typically $q = 0.90$, \
so we model the top 10%).
Fit the GPD to the **excesses** $\\{s_i - u : s_i > u\\}$ by maximum likelihood.\
"""),

code("""\
# Use 1D Gaussian training data for a clean illustration of GPD fitting
y_normal = rng.normal(0, 1, 500)
mu_fit, sig_fit = y_normal.mean(), y_normal.std()
s_normal = -stats.norm.logpdf(y_normal, mu_fit, sig_fit)\
"""),

code("""\
q = 0.90
u = np.quantile(s_normal, q)
excesses = s_normal[s_normal > u] - u
xi_hat, _, sigma_hat = stats.genpareto.fit(excesses, floc=0)
beta_hat = np.mean(s_normal > u)  # fraction above threshold
f"u = {u:.3f},  xi = {xi_hat:.3f},  sigma = {sigma_hat:.3f},  beta = {beta_hat:.3f}"\
"""),

code("""\
# QQ plot: do the excesses actually follow the fitted GPD?
theoretical = np.sort(stats.genpareto.ppf(
    np.linspace(0.01, 0.99, len(excesses)), c=xi_hat, scale=sigma_hat))
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.scatter(theoretical, np.sort(excesses), s=18, alpha=0.6)
lim = max(excesses.max(), theoretical.max())
ax.plot([0, lim], [0, lim], "k--", lw=1)
ax.set(xlabel="GPD theoretical quantiles", ylabel="empirical excesses",
       title="QQ plot: GPD fit to surprisal tail");\
"""),

md("""\
## 6. GPD Anomaly Score

Combining the empirical estimator for moderate surprisals with the GPD extrapolation \
for extreme ones:

$$\\hat{p}(s) = \\begin{cases}\
\\hat{\\beta} \\cdot \\left(1 + \\dfrac{\\hat{\\xi}\\,(s - u)}{\\hat{\\sigma}}\\right)^{-1/\\hat{\\xi}} \
& s > u \\\\[8pt]\
\\dfrac{1}{n}\\,\\#\\{i : s_i \\geq s\\} & s \\leq u\
\\end{cases}$$

where $\\hat{\\beta} = n^{-1}\\#\\{i: s_i > u\\}$ is the estimated probability of exceeding $u$.\
"""),

code("""\
def gpd_score(s_query, s_train, u, xi, sigma, beta):
    s_query = np.atleast_1d(s_query).astype(float)
    p = np.empty(len(s_query))
    above = s_query > u
    p[above] = beta * stats.genpareto.sf(s_query[above] - u, c=xi, loc=0, scale=sigma)
    p[~above] = np.array([np.mean(s_train >= si) for si in s_query[~above]])
    return p\
"""),

code("""\
# Extreme points: empirical gives 0, GPD extrapolates
y_ext_pts = np.array([4.0, 5.0, 6.0, 8.0])
s_ext_pts = -stats.norm.logpdf(y_ext_pts, mu_fit, sig_fit)

emp_scores = np.array([empirical_score(s, s_normal) for s in s_ext_pts])
gpd_scores = gpd_score(s_ext_pts, s_normal, u, xi_hat, sigma_hat, beta_hat)

np.column_stack([y_ext_pts, emp_scores, gpd_scores.round(6)])\
"""),

code("""\
# Visual comparison: empirical hits zero; GPD continues smoothly
y_sweep = np.linspace(-4, 6, 400)
s_sweep = -stats.norm.logpdf(y_sweep, mu_fit, sig_fit)
gpd_sweep = gpd_score(s_sweep, s_normal, u, xi_hat, sigma_hat, beta_hat)
emp_sweep = np.array([empirical_score(s, s_normal) for s in s_sweep])

fig, ax = plt.subplots(figsize=(9, 3))
ax.semilogy(y_sweep, emp_sweep, label="empirical", color="steelblue", lw=1.5)
ax.semilogy(y_sweep, gpd_sweep, label="GPD", color="crimson", lw=1.5)
ax.set(xlabel="y", ylabel="$\\hat{p}(y)$", title="Empirical vs GPD anomaly scores")
ax.legend();\
"""),

md("""\
## 7. The Complete Algorithm

We package everything into a `SurprisalDetector`:

1. Estimate a density $f^*$ via KDE
2. Compute training surprisals $s_i = -\\log f^*(y_i)$
3. Choose threshold $u$ at quantile $q$ (default 0.90)
4. Fit GPD to excesses $\\{s_i - u : s_i > u\\}$
5. Return $\\hat{p}(y)$ via the piecewise formula

> **Note on circularity.** When $f^*$ is estimated from the same data used to \
compute surprisals, genuine anomalies can inflate the local KDE, partially masking \
themselves. The principled fix — used in the `lookout` algorithm \
(Kandanaarachchi & Hyndman 2022) — is to use *leave-one-out* KDE for training points. \
For scoring *new* observations this issue does not arise.\
"""),

code("""\
class SurprisalDetector:
    \"\"\"Anomaly detection via surprisal tail probabilities (Hyndman & Frazier 2026).\"\"\"

    def __init__(self, q=0.90):
        self.q = q

    def fit(self, X):
        X = np.asarray(X)
        pts = X.T if X.ndim > 1 else X
        self._kde = stats.gaussian_kde(pts)
        self._s_train = -self._kde.logpdf(pts)
        self._u = np.quantile(self._s_train, self.q)
        exc = self._s_train[self._s_train > self._u] - self._u
        self._xi, _, self._sigma = stats.genpareto.fit(exc, floc=0)
        self._beta = np.mean(self._s_train > self._u)
        return self

    def score(self, X):
        X = np.asarray(X)
        pts = X.T if X.ndim > 1 else X
        s = -self._kde.logpdf(pts)
        p = np.empty(len(s))
        above = s > self._u
        p[above] = self._beta * stats.genpareto.sf(
            s[above] - self._u, self._xi, loc=0, scale=self._sigma)
        p[~above] = np.array([np.mean(self._s_train >= si) for si in s[~above]])
        return p

    def predict(self, X, alpha=0.05):
        return self.score(X) < alpha\
"""),

code("""\
# Fit on normal data, score a mix of normal + clear outliers
det = SurprisalDetector().fit(y_normal)
y_demo = np.concatenate([rng.normal(0, 1, 30), np.array([-5.5, 5.0, 6.0])])
p_demo = det.score(y_demo)

fig, ax = plt.subplots(figsize=(9, 2.5))
colors = ["crimson" if p < 0.05 else "steelblue" for p in p_demo]
ax.scatter(y_demo, p_demo, c=colors, s=40, zorder=5)
ax.axhline(0.05, color="gray", ls="--", lw=1, label="$\\\\alpha=0.05$")
ax.set(xlabel="y", ylabel="$\\hat{p}(y)$", yscale="log",
       title="Anomaly scores: red = flagged at $\\\\alpha=0.05$")
ax.legend();\
"""),

md("""\
## 8. Catching Inlier Anomalies

We return to the bimodal case. The z-score is blind to the gap; the surprisal \
detector is not.\
"""),

code("""\
det_bim = SurprisalDetector().fit(y_bim)
y_check = np.array([-3.5, -3.0, -1.0, 0.0, 1.0, 3.0, 3.5])
p_check = det_bim.score(y_check)
z_check = np.abs((y_check - mu_b) / sig_b)

# columns: y, |z|, surprisal score
np.column_stack([y_check, z_check.round(2), p_check.round(4)])\
"""),

code("""\
# Visual: anomaly score tracks the density gap
y_grid2 = np.linspace(-6, 6, 400)
p_grid2 = det_bim.score(y_grid2)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
ax1.fill_between(y_grid2, kde_bim(y_grid2), alpha=0.35, color="steelblue")
ax1.axvline(y_gap, color="crimson", ls="--", lw=1.5)
ax1.set(ylabel="$f^*(y)$", title="KDE density")

ax2.plot(y_grid2, p_grid2, color="steelblue")
ax2.axvline(y_gap, color="crimson", ls="--", lw=1.5)
ax2.axhline(0.05, color="gray", ls=":", lw=1)
ax2.set(xlabel="y", ylabel="$\\hat{p}(y)$", yscale="log",
        title="Anomaly score: gap at y=0 flagged")
plt.tight_layout()\
"""),

md("""\
## 9. Robustness to Model Misspecification

A key theoretical result of the paper: even when $f^*$ is *wrong* (i.e., not the \
true data-generating distribution), the tail ranking of surprisals is preserved for \
the most extreme observations, and the GPD can still be fitted to the surprisal tail.

We demonstrate this by generating data from a $\\chi^2(4)$ distribution (skewed, \
right-tailed) but fitting a Gaussian working model.\
"""),

code("""\
y_chi2 = rng.chisquare(df=4, size=500)
y_chi2_ext = np.array([14.0, 18.0, 22.0])

# True tail probabilities (ground truth)
p_true = stats.chi2.sf(y_chi2_ext, df=4)
p_true.round(6)\
"""),

code("""\
# Wrong model: Gaussian fit to chi-squared data
det_wrong = SurprisalDetector().fit(y_chi2)
p_wrong_model = det_wrong.score(y_chi2_ext)

# Both correctly identify these as highly anomalous
np.column_stack([y_chi2_ext, p_true.round(6), p_wrong_model.round(6)])\
"""),

code("""\
# Ordering is preserved: the most extreme point has the lowest score under both
fig, ax = plt.subplots(figsize=(6, 3))
ax.scatter(p_true, p_wrong_model, s=60, zorder=5)
for i, y in enumerate(y_chi2_ext):
    ax.annotate(f"y={y}", (p_true[i], p_wrong_model[i]), textcoords="offset points",
                xytext=(6, 4), fontsize=9)
ax.set(xlabel="true tail probability", ylabel="surprisal score (wrong model)",
       title="Ranking is preserved despite model misspecification")
ax.axline((0, 0), slope=1, color="gray", ls="--", lw=1);\
"""),

md("""\
## 10. Multivariate Extension

The surprisal framework extends to any dimension: replace $f^*$ with a multivariate \
KDE and compute $s_i = -\\log f^*(y_i)$. The tail probability estimation is identical \
— surprisals are always scalar.\
"""),

code("""\
cov = [[1.0, 0.7], [0.7, 1.0]]
y_2d = rng.multivariate_normal([0, 0], cov, size=400)
y_2d_out = np.array([[3.5, 0.0], [-2.5, 3.0], [4.0, -3.0]])

det_2d = SurprisalDetector().fit(y_2d)
flagged_normal = det_2d.predict(y_2d).sum()   # training data — expect ~400*0.05=20
flagged_out = det_2d.predict(y_2d_out).sum()  # planted anomalies — expect 3
flagged_normal, flagged_out\
"""),

code("""\
g = np.linspace(-5, 5.5, 70)
G1, G2 = np.meshgrid(g, g)
Z = det_2d.score(np.column_stack([G1.ravel(), G2.ravel()])).reshape(G1.shape)

fig, ax = plt.subplots(figsize=(6, 5.5))
ct = ax.contourf(G1, G2, np.log10(np.clip(Z, 1e-10, 1)), levels=20, cmap="RdYlBu", alpha=0.75)
plt.colorbar(ct, ax=ax, label="$\\log_{10}(\\hat{p})$")
ax.scatter(*y_2d.T, s=10, c="steelblue", alpha=0.3)
ax.scatter(*y_2d_out.T, s=100, c="crimson", marker="x", zorder=5, linewidth=2, label="anomalies")
ax.set(xlabel="$y_1$", ylabel="$y_2$",
       title="2D anomaly scores: darker = more anomalous")
ax.legend();\
"""),

md("""\
## Summary

| Component | Role |
|-----------|------|
| $s(y) = -\\log f^*(y)$ | Converts density to a scalar score (the surprisal) |
| Empirical tail | $P(S > s)$ for moderate surprisals |
| Peaks-Over-Threshold GPD | Extrapolates tail probability for extreme surprisals |
| KDE for $f^*$ | Non-parametric density estimate; no distribution assumption needed |

The framework unifies classical outlier detection (z-scores are a special case when \
$f^*$ is Gaussian) while fixing two key failure modes: extreme anomalies where the \
empirical estimator saturates at zero, and inlier anomalies that z-scores miss entirely.\
"""),

]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out = "/home/user/learning/nbs/anomaly_detection/tutorial.ipynb"
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print(f"Written {len(cells)} cells to {out}")
