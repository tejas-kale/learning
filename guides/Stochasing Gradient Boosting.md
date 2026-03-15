# Stochastic Gradient Boosting

**Jerome H. Friedman**  
Department of Statistics and Stanford Linear Accelerator Center, Stanford University, Stanford, CA 94305, USA

*Computational Statistics & Data Analysis 38 (2002) 367–378*

---

## Abstract

Gradient boosting constructs additive regression models by sequentially fitting a simple parameterized function (base learner) to current "pseudo"-residuals by least squares at each iteration. The pseudo-residuals are the gradient of the loss functional being minimized, with respect to the model values at each training data point evaluated at the current step. It is shown that both the approximation accuracy and execution speed of gradient boosting can be substantially improved by incorporating randomization into the procedure. Specifically, at each iteration a subsample of the training data is drawn at random (without replacement) from the full training data set. This randomly selected subsample is then used in place of the full sample to fit the base learner and compute the model update for the current iteration. This randomized approach also increases robustness against overcapacity of the base learner.

---

## 1. Gradient Boosting

In the function estimation problem one has a system consisting of a random "output" or "response" variable $y$ and a set of random "input" or "explanatory" variables $\mathbf{x} = \{x_1, \ldots, x_n\}$. Given a "training" sample $\{y_i, \mathbf{x}_i\}_1^N$ of known $(y, \mathbf{x})$ values, the goal is to find a function $F^*(\mathbf{x})$ that maps $\mathbf{x}$ to $y$, such that over the joint distribution of all $(y, \mathbf{x})$ values, the expected value of some specified loss function $\Psi(y, F(\mathbf{x}))$ is minimized:

$$F^*(\mathbf{x}) = \arg\min_{F(\mathbf{x})} E_{y,\mathbf{x}}\,\Psi(y, F(\mathbf{x})) \tag{1}$$

Boosting approximates $F^*(\mathbf{x})$ by an "additive" expansion of the form:

$$F(\mathbf{x}) = \sum_{m=0}^{M} \beta_m h(\mathbf{x}; \mathbf{a}_m) \tag{2}$$

where the functions $h(\mathbf{x}; \mathbf{a})$ ("base learner") are usually chosen to be simple functions of $\mathbf{x}$ with parameters $\mathbf{a} = \{a_1, a_2, \ldots\}$. The expansion coefficients $\{\beta_m\}_0^M$ and the parameters $\{\mathbf{a}_m\}_0^M$ are jointly fit to the training data in a forward "stagewise" manner. One starts with an initial guess $F_0(\mathbf{x})$, and then for $m = 1, 2, \ldots, M$:

$$(\beta_m, \mathbf{a}_m) = \arg\min_{\beta, \mathbf{a}} \sum_{i=1}^{N} \Psi(y_i,\, F_{m-1}(\mathbf{x}_i) + \beta h(\mathbf{x}_i; \mathbf{a})) \tag{3}$$

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \beta_m h(\mathbf{x}; \mathbf{a}_m) \tag{4}$$

Gradient boosting (Friedman, 1999) approximately solves (3) for arbitrary differentiable loss functions $\Psi(y, F(\mathbf{x}))$ with a two-step procedure. First, the function $h(\mathbf{x}; \mathbf{a})$ is fit by least squares:

$$\mathbf{a}_m = \arg\min_{\mathbf{a}, \beta} \sum_{i=1}^{N} [\tilde{y}_{im} - h(\mathbf{x}_i; \mathbf{a})]^2 \tag{5}$$

to the current "pseudo"-residuals:

$$\tilde{y}_{im} = -\left[\frac{\partial \Psi(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)}\right]_{F(\mathbf{x}) = F_{m-1}(\mathbf{x})} \tag{6}$$

Then, given $h(\mathbf{x}; \mathbf{a}_m)$, the optimal value of the coefficient $\beta_m$ is determined:

$$\beta_m = \arg\min_{\beta} \sum_{i=1}^{N} \Psi(y_i,\, F_{m-1}(\mathbf{x}_i) + \beta h(\mathbf{x}_i; \mathbf{a}_m)) \tag{7}$$

This strategy replaces a potentially difficult function optimisation problem (3) by one based on least squares (5), followed by a single parameter optimisation (7) based on the general loss criterion $\Psi$.

### Gradient Tree Boosting

Gradient tree boosting specialises this approach to the case where the base learner $h(\mathbf{x}; \mathbf{a})$ is an $L$ terminal node regression tree. At each iteration $m$, a regression tree partitions the $\mathbf{x}$ space into $L$ disjoint regions $\{R_{lm}\}_1^L$ and predicts a separate constant value in each one:

$$h(\mathbf{x}; \{R_{lm}\}_1^L) = \sum_{l=1}^{L} \bar{y}_{lm} \cdot \mathbf{1}(\mathbf{x} \in R_{lm}) \tag{8}$$

where $\bar{y}_{lm} = \text{mean}_{\mathbf{x}_i \in R_{lm}}(\tilde{y}_{im})$ is the mean of (6) in each region $R_{lm}$.

With regression trees, (7) can be solved separately within each region $R_{lm}$:

$$\gamma_{lm} = \arg\min_{\gamma} \sum_{\mathbf{x}_i \in R_{lm}} \Psi(y_i,\, F_{m-1}(\mathbf{x}_i) + \gamma)$$

The current approximation $F_{m-1}(\mathbf{x})$ is then separately updated in each corresponding region:

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot \gamma_{lm} \cdot \mathbf{1}(\mathbf{x} \in R_{lm})$$

The "shrinkage" parameter $0 < \nu \leq 1$ controls the learning rate of the procedure. Empirically, small values ($\nu \leq 0.1$) lead to much better generalisation error.

---

## Algorithm 1: Gradient TreeBoost

```
1.  F_0(x) = argmin_γ Σ Ψ(y_i, γ)
2.  For m = 1 to M do:
3.      ỹ_im = −[∂Ψ(y_i, F(x_i)) / ∂F(x_i)]_{F=F_{m-1}},   i = 1..N
4.      {R_lm}_1^L = L-terminal node tree({ỹ_im, x_i}_1^N)
5.      γ_lm = argmin_γ  Σ_{x_i ∈ R_lm} Ψ(y_i, F_{m-1}(x_i) + γ)
6.      F_m(x) = F_{m-1}(x) + ν · γ_lm · 1(x ∈ R_lm)
7.  endFor
```

Specific algorithms based on this template exist for:
- **Least squares:** $\Psi(y, F) = (y - F)^2$
- **Least absolute deviation:** $\Psi(y, F) = |y - F|$
- **Huber M:** $\Psi(y, F) = (y-F)^2 \cdot \mathbf{1}(|y-F| \leq \delta) + 2\delta(|y-F| - \delta/2) \cdot \mathbf{1}(|y-F| > \delta)$
- **K-class multinomial negative log-likelihood** (classification)

---

## 2. Stochastic Gradient Boosting

Motivated by Breiman's bagging procedure (1996), a minor modification was made to gradient boosting (Algorithm 1) to incorporate randomness. Specifically, at each iteration a subsample of the training data is drawn at random **(without replacement)** from the full training data set. This randomly selected subsample is then used, instead of the full sample, to fit the base learner (line 4) and compute the model update for the current iteration (line 5).

Let $\{y_i, \mathbf{x}_i\}_1^N$ be the entire training data sample and $\{\pi(i)\}_1^N$ be a random permutation of $\{1, \ldots, N\}$. A random subsample of size $\tilde{N} < N$ is given by $\{y_{\pi(i)}, \mathbf{x}_{\pi(i)}\}_1^{\tilde{N}}$.

---

## Algorithm 2: Stochastic Gradient TreeBoost

```
1.  F_0(x) = argmin_γ Σ Ψ(y_i, γ)
2.  For m = 1 to M do:
3.      {π(i)}_1^N = random permutation of {i}_1^N
4.      ỹ_{π(i)m} = −[∂Ψ(y_{π(i)}, F(x_{π(i)})) / ∂F(x_{π(i)})]_{F=F_{m-1}},   i = 1..Ñ
5.      {R_lm}_1^L = L-terminal node tree({ỹ_{π(i)m}, x_{π(i)}}_1^Ñ)
6.      γ_lm = argmin_γ  Σ_{x_{π(i)} ∈ R_lm} Ψ(y_{π(i)}, F_{m-1}(x_{π(i)}) + γ)
7.      F_m(x) = F_{m-1}(x) + ν · γ_lm · 1(x ∈ R_lm)
8.  endFor
```

**Key parameter:** the sampling fraction $f = \tilde{N}/N$.

- $f = 1$ introduces no randomness (equivalent to Algorithm 1).
- The smaller $f$, the more randomness introduced across successive iterations.
- $f = 0.5$ is roughly equivalent to drawing bootstrap samples at each iteration.
- Smaller $f$ also reduces computation by a factor of $f$, but increases variance of individual base learner estimates.

---

## 3. Simulation Studies

### Performance Metric

Performance comparisons use the average absolute error:

$$A(\hat{F}) = E_\mathbf{x} |F^*(\mathbf{x}) - \hat{F}(\mathbf{x})| \tag{9}$$

relative to the best performer across methods:

$$R(\hat{F}_k) = A(\hat{F}_k) / \min_l \{A(\hat{F}_l)\} \tag{10}$$

### 3.1 Regression — Gaussian Errors ($N = 500$)

- Best sampling fraction: approximately $f = 0.4$
- Typical improvement over no sampling: **11% in absolute error** (22% on squared-error scale)
- $f = 0.2$ or $f = 0.3$ still give considerable improvement with $3\times$ or $5\times$ speed-up respectively
- Randomisation also reduces dispersion (i.e., more consistent performance across different target functions)

### 3.1 Regression — Gaussian Errors ($N = 5000$)

- Optimal fraction closer to $f = 0.6$
- Typical improvement: 1–11% absolute error, median 5%
- Speed benefits more pronounced at larger $N$

### Effect of Tree Size

- Optimal base learner size: $L = 6$ terminal nodes (for both deterministic and stochastic)
- Randomisation ($f = 0.5$) substantially mitigates over-fitting from larger trees
- Going from $L = 6$ to $L = 41$: increase in median relative error is **one third** as large with $f = 0.5$ vs $f = 1.0$
- Stochastic sampling is **more effective** at reducing error with larger (higher-capacity) trees

### 3.1 Regression — Slash Errors

- Slash distribution: very thick tails, many outliers
- Performance gain through random sampling is roughly **half** that achieved with Gaussian errors
- For large samples, improvement relatively insensitive to $f$ in range $0.5 \leq f \leq 0.8$

### 3.2 Classification

- Binary output $y \in \{-1, 1\}$, loss: deviance $\Psi(y, \hat{F}) = 2\log(1 + \exp(-2y\hat{F}))$
- Randomisation beneficial on average, but **less universally so** than with regression
- Distributions for $f$ close to optimal ($0.5 \leq f \leq 0.8$) have higher medians and larger spreads
- No sampling ($f = 1.0$) outperformed all sampling fractions on 3/100 targets ($N=500$) and 5/100 ($N=5000$)

---

## 4. Discussion

The accuracy of gradient boosting can be substantially improved by training the base learner on randomly selected data subsets at each iteration. Key insights:

- **Variance reduction** appears to be the primary mechanism: smaller subsamples increase per-tree variance but reduce correlation between trees across iterations, and the latter dominates.
- Most effective for **small samples** and **high-capacity base learners**.
- Stochastic gradient boosting can be viewed as a **boosting–bagging hybrid**.
- Suggests stochastic AdaBoost may also benefit from drawing smaller-than-full samples at each iteration, beyond implementation convenience.

---

## References

- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 26, 123–140.
- Breiman, L. (1999). Using adaptive bagging to debias regressions. Technical Report, UC Berkeley.
- Freund, Y. & Schapire, R. (1996). Experiments with a new boosting algorithm. *ICML*, 148–156.
- Friedman, J.H. (1999). Greedy function approximation: a gradient boosting machine. Technical Report, Stanford University.
- Friedman, J.H., Hastie, T. & Tibshirani, R. (1998). Additive logistic regression: a statistical view of boosting. Technical Report, Stanford University.