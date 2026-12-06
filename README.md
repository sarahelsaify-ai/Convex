# Portfolio Optimization with Convex & Non-Convex Models

Markowitz mean-variance portfolio optimization on 10 US tech stocks, solved with **CVXPY**. The project builds the original convex model, proves it is convex, breaks convexity with a realistic constraint, then restores it and compares the three cases.

**Stocks:** AAPL, AMD, AMZN, AVGO, GOOGL, META, MSFT, NVDA, ORCL, TSLA

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Team & Responsibilities](#2-team--responsibilities)
3. [Dataset & Preprocessing (Member 1)](#3-dataset--preprocessing-member-1)
4. [Financial Model Formulation (Member 2)](#4-financial-model-formulation-member-2)
5. [Original Convex Model (Member 3)](#5-original-convex-model-member-3)
6. [Convexity Proof (Member 4)](#6-convexity-proof-member-4)
7. [Non-Convex Model & Restoring Convexity (Member 5)](#7-non-convex-model--restoring-convexity-member-5)
8. [Visualization, Comparison & Presentation (Member 6)](#8-visualization-comparison--presentation-member-6)
9. [How to Run](#9-how-to-run)
10. [Limitations](#10-limitations)

---

## 1. Project Structure

```
portfolio-optimization/
│
├── README.md
│
├── data/
│   ├── raw/
│   │   └── us_tech_giants_daily_history.txt
│   └── processed/
│       ├── prices_adj_close.csv
│       └── daily_returns.csv
│
├── notebooks/
│   └── 01_financial_data_analysis.ipynb          # Members 1 to 5 (Sections 1 to 12)
│
├── docs/
│   ├── convexity_proof                           # Member 4
│   ├── non_convex_report                         # Member 5
│   ├── final_report                              # Member 6
│   └── presentation                              # Member 6
│
└── figures/                                      # Member 6
    ├── stock_trends.png
    ├── portfolio_allocation.png
    ├── risk_vs_return.png
    └── models_comparison.png
```

| Folder | Content |
|---|---|
| `data/raw` | Original dataset, never edited |
| `data/processed` | Cleaned prices and daily returns (output of Member 1) |
| `notebooks` | All code, numbered in the order it should be run |
| `docs` | Written deliverables: proof, reports, presentation |
| `figures` | Plots used in the report and presentation |

---

## 2. Team & Responsibilities

| Member | Role | Deliverable |
|---|---|---|
| 1 | Dataset Collection & Preprocessing | Clean dataset ready for use |
| 2 | Financial Model Formulation | Complete mathematical model |
| 3 | Original Convex Model Using CVXPY | Model code and its results |
| 4 | Determine Convexity & Mathematical Proof | Mathematical convexity proof |
| 5 | Non-Convex Model & Restore Convexity | Modified model, restored model, and their results |
| 6 | Visualization, Comparison & Presentation | Plots, report, and final presentation |

*(Add member names next to each role.)*

---

## 3. Dataset & Preprocessing (Member 1)

**Source file:** `data/raw/us_tech_giants_daily_history.txt` (daily OHLCV history).

| Item | Value |
|---|---|
| Raw rows | 126,329 |
| Raw columns | Date, Ticker, Open, High, Low, Close, Adj Close, Volume, Stock Splits, Dividends |
| Tickers in file | the 10 stocks above plus `^GSPC`, `^TNX`, `^VIX` |
| Raw date range | 1927-12-30 to 2026-11-19 |

**Cleaning steps:**

1. Checked that the required columns exist.
2. Converted `Date` to datetime and price/volume columns to numbers.
3. Checked for missing values, duplicates, infinite values, non-positive prices, and rows where `High < Low`. None were found in the raw file.
4. Kept the 10 target stocks and pivoted `Adj Close` into a table (dates × tickers).
5. Kept dates from **2015-01-02** and dropped days with missing prices.
6. Computed daily returns with `pct_change()`.
7. Ran final checks (no NaN or inf, 10 columns, sorted dates).

**Outputs (`data/processed`):**

| File | Shape | Description |
|---|---|---|
| `prices_adj_close.csv` | 2988 × 10 | Adjusted close prices, 2015-01-02 to 2026-11-18 |
| `daily_returns.csv` | 2987 × 10 | Daily returns |

---

## 4. Financial Model Formulation (Member 2)

**Decision variables:** $w \in \mathbb{R}^{10}$, where $w_i$ is the fraction of capital invested in stock $i$.

**Parameters** (annualized, 252 trading days):

- Expected returns: $\mu = 252 \cdot \mathbb{E}[R]$
- Covariance matrix: $\Sigma = 252 \cdot \text{Cov}(R)$
- Target return: $R_{target} = \frac{1}{10}\sum_i \mu_i \approx 35.28\%$ (return of an equal-weight portfolio)

**Model:**

$$
\begin{aligned}
\min_{w \in \mathbb{R}^{10}} \quad & w^T \Sigma w \\
\text{s.t.} \quad & \mathbf{1}^T w = 1 \\
& \mu^T w \ge R_{target} \\
& w \ge 0
\end{aligned}
$$

| Ticker | Expected return | Volatility |
|---|---|---|
| AAPL | 26.72% | 28.64% |
| AMD | 62.46% | 60.30% |
| AMZN | 29.53% | 33.11% |
| AVGO | 40.40% | 39.76% |
| GOOGL | 24.33% | 29.26% |
| META | 24.75% | 38.00% |
| MSFT | 25.34% | 27.61% |
| NVDA | 59.99% | 48.10% |
| ORCL | 15.47% | 35.02% |
| TSLA | 43.75% | 56.98% |

---

## 5. Original Convex Model (Member 3)

```python
w = cp.Variable(n)
objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma)))
constraints = [cp.sum(w) == 1, mu @ w >= R_target, w >= 0]
problem = cp.Problem(objective, constraints)
problem.solve()
```

**Result:**

| Variance | Volatility | Return | Stocks held |
|---|---|---|---|
| 0.07308 | 27.03% | 35.28% | 9 |

| AAPL | AMD | AMZN | AVGO | GOOGL | META | MSFT | NVDA | ORCL | TSLA |
|---|---|---|---|---|---|---|---|---|---|
| 25.46% | 7.16% | 10.87% | 12.46% | 12.17% | 0% | 17.33% | 12.71% | 0.08% | 1.74% |

---

## 6. Convexity Proof (Member 4)

Full proof: `docs/convexity_proof`. Summary:

- **Objective:** $f(w) = w^T\Sigma w$ is a quadratic form with Hessian $\nabla^2 f = 2\Sigma$.
- **$\Sigma \succeq 0$:** it is a scaled sum of outer products of centered returns, so $x^T\Sigma x = \frac{252}{T-1}\sum_t \big(x^T(R_t-\bar r)\big)^2 \ge 0$. On this data the smallest eigenvalue of $\Sigma$ is about 0.0248, so $\Sigma \succ 0$.
- **Variance is convex:** by the second-order condition, and directly from the definition since
  $\theta f(x) + (1-\theta) f(y) - f(\theta x + (1-\theta) y) = \theta(1-\theta)(x-y)^T\Sigma(x-y) \ge 0$.
- **Constraints are convex:** a hyperplane (budget), a halfspace (target return), and the nonnegative orthant (no short-selling). Their intersection is convex, bounded, and nonempty.
- **Conclusion:** convex objective over a convex feasible set is a convex quadratic program. Every local minimum is global, and since $\Sigma \succ 0$ the optimal portfolio is unique.

---

## 7. Non-Convex Model & Restoring Convexity (Member 5)

**Code:** `notebooks/01_financial_data_analysis.ipynb`, Section 12
**Report:** `docs/non_convex_report`

**Modified model:** the original model plus

$$\|w\|_0 \le K = 4 \qquad\text{and}\qquad w_i = 0 \;\text{ or }\; w_i \ge \delta = 5\%$$

(at most 4 stocks, and each purchased stock must be at least 5% of the portfolio).

**Why it is non-convex:** the feasible set is a union of lower-dimensional pieces, one for each allowed set of stocks, and the domain $\{0\}\cup[\delta,1]$ of each weight has a gap. Two feasible 4-stock portfolios can have a midpoint with 5 stocks, which breaks the constraint. The objective is still convex; the feasible set is not.

**Solving it:** CVXPY rejects the constraint (not DCP). With 10 stocks, the model is solved exactly by trying every set of 1 to 4 stocks (385 convex problems, 329 feasible).

**Restoring convexity:**

1. **Remove the constraint:** back to the original model, which gives a lower bound on risk.
2. **Reweighted $\ell_1$ + polish:** solve a convex problem with a penalty $\lambda\sum_i c_i w_i$, $c_i = 1/(w_i+\epsilon)$, several times; keep the 4 largest weights; re-solve a convex problem on those stocks with $w_i \ge \delta$.

**Results:**

| Model | Variance | Volatility | Return | Stocks |
|---|---|---|---|---|
| Original (convex) | 0.07308 | 27.03% | 35.28% | 9 |
| Modified (non-convex, exact) | 0.07688 | 27.73% | 35.28% | 4 |
| Restored (reweighted $\ell_1$ + polish) | 0.07688 | 27.73% | 35.28% | 4 |

Optimal 4-stock portfolio: AAPL 33.5%, MSFT 29.7%, NVDA 20.1%, AVGO 16.7%.

The constraint costs about +5.2% variance (+2.6% volatility).

---

## 8. Visualization, Comparison & Presentation (Member 6)

Planned outputs (saved in `figures/` and `docs/`):

- Stock price trends (normalized adjusted close, 2015 to 2026)
- Portfolio allocation charts for the three cases
- Risk vs. return plot (individual stocks and the three portfolios)
- Comparison of Original, Modified (non-convex) and Restored models
- Final report and presentation

---

## 9. How to Run

```bash
pip install cvxpy numpy pandas matplotlib seaborn plotly scipy scikit-learn statsmodels jupyter
```

1. Open `notebooks/01_financial_data_analysis.ipynb` and run it from top to bottom. It reads `data/raw/us_tech_giants_daily_history.txt` and writes the two CSV files to `data/processed/`.
2. Start Jupyter from inside the `notebooks/` folder, because the file paths in the notebook are relative to it (for example `../data/processed/daily_returns.csv`).

---

## 10. Limitations

- Expected returns are historical averages. They are noisy and are not forecasts.
- Results depend on the 2015 to 2026 window and on the 10 chosen stocks (all are current large winners, so there is survivorship bias).
- No transaction costs, taxes, or rebalancing are modeled.
- Reweighted $\ell_1$ is a heuristic. Its result depends on $\lambda$ (variance between 0.0769 and 0.0795 in the tested range), and it only matched the exact optimum for some values.
- Trying every set of stocks only works because there are 10 stocks. A larger universe needs a mixed-integer solver.
