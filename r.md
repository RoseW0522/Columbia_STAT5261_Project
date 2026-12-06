# STAT5261 Final Project

## Portfolio Diversification, Dependence, and Tail Risk: An Empirical Analysis of U.S. Sector ETFs

**Author:** Ruisi Wang (rw3190@columbia.edu)  
**Course:** STAT5261, Fall 2026 — Columbia University  
**Instructor:** Professor Hammou El Barmi

## 1. Project Overview

This project investigates whether diversification across U.S. equity sectors effectively reduces portfolio risk. It examines how short-sale constraints, risk-free asset allocation, marginal return distributions, and dependence structures affect portfolio performance and tail risk. Principal component analysis (PCA) and factor models are used to identify common risk exposures and assess asset redundancy.

## 2. Data and Experimental Settings

The data are obtained from Yahoo Finance using adjusted closing prices. Monthly prices from November 2016 to November 2026 produce 120 monthly log-return observations from December 2016 to November 2026. SPY is used as the market benchmark and is excluded from the investable asset universe.

| Ticker | Sector |
|---|---|
| XLK | Technology |
| XLF | Financials |
| XLE | Energy |
| XLV | Health Care |
| XLY | Consumer Discretionary |
| XLP | Consumer Staples |
| XLI | Industrials |
| XLU | Utilities |
| XLB | Materials |
| XLRE | Real Estate |

| Parameter | Value |
|---|---|
| Initial portfolio value | $100,000 |
| Annual risk-free rate | 4.5% |
| Monthly risk-free rate | 0.375% |
| Target expected monthly return | 1.357% (sample-based; rounded) |
| Risk horizon | One month |
| VaR and ES confidence levels | 95% and 99% |
| Monte Carlo simulations | 100,000 per copula |
| PCA variance thresholds | 70%, 80%, and 90% |
| Random seed | 5261 |

## 3. Analysis Framework

| Research question | Methods |
|---|---|
| RQ1 — Empirical Analysis of Returns | Descriptive statistics, histograms, Q-Q plots, Jarque–Bera tests, Normal and location-scale Student-t marginal fitting, AIC/BIC. |
| RQ2 — Portfolio Construction | Mean-variance optimization with and without short sales, minimum-variance portfolios, target-return portfolios, risk-free allocations, efficient frontiers. |
| RQ3 — CAPM and Performance | CAPM regressions against SPY, HC3 confidence intervals, market beta, alpha, Sharpe ratios. |
| RQ4 — Dependence Modeling | Pearson, Spearman and Kendall correlations; Gaussian, Clayton, Frank, Gumbel and Student-t copulas; tail dependence. |
| RQ5 — Risk Measurement | Historical and copula-simulated Value-at-Risk (VaR) and Expected Shortfall (ES); marginal-distribution sensitivity. |
| RQ6 — PCA and Factor Models | Covariance and correlation PCA, explained variance, factor exposures, portfolio variance decomposition and reduced asset universe. |

### Portfolio Definitions

| ID | Portfolio | Short sales |
|---|---|---|
| P0 | Equal-weight benchmark | No |
| P1 | Global minimum variance, risky assets only | Allowed |
| P2 | Global minimum variance, risky assets only | Prohibited |
| P3 | Target return, risky assets only | Allowed |
| P4 | Target return, risky assets only | Prohibited |
| P5 | Target return, risky and risk-free assets | Allowed |
| P6 | Target return, risky and risk-free assets | Prohibited |

P5 permits borrowing at the assumed risk-free rate; P6 prohibits borrowing. P3–P6 use the same target return. The target is determined by the script's feasibility rule (the initial candidate is 0.8% monthly; otherwise, the midpoint of the common feasible upper-branch interval is used).

## 4. Project Structure

The submitted archive is organized as follows:

```text
STAT5261_ACM_Submission/
├── README.md                       # Project overview and reproduction guide
├── report.tex                      # ACM-format LaTeX report
├── report.pdf                      # Final report
├── code/
│   ├── final_project.py             # Complete RQ1–RQ6 analysis pipeline
│   ├── requirements.txt             # Python dependencies
│   └── README.md                    # Detailed implementation documentation
├── data/
│   ├── monthly_adjusted_prices.csv
│   ├── monthly_log_returns.csv
│   └── monthly_simple_returns.csv
├── tables/                         # 44 analysis CSV files
│   ├── rq1_*.csv
│   ├── rq2_*.csv
│   ├── rq3_*.csv
│   ├── rq4_*.csv
│   ├── rq5_*.csv
│   └── rq6_*.csv
└── images/                         # 17 supporting figures
```

Place this README in the extracted archive's root directory. The report and supplied results are based on the completed Yahoo Finance empirical run.

## 5. Installation and Reproduction

Python 3.10 or later is recommended. From the extracted submission directory, run the following commands on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
```

On Windows PowerShell, activate the environment using `.venv\Scripts\Activate.ps1` instead. The dependencies include NumPy, pandas, SciPy, statsmodels, Matplotlib, seaborn and yfinance.

### Reproduce the submitted analysis using the supplied data

```bash
python code/final_project.py --prices data/monthly_adjusted_prices.csv --output results_reproduced
```

This uses the archived adjusted-price dataset instead of downloading new data. The same default simulation size, seed and target-selection rule are used. Minor numerical differences may occur because the supplied CSV uses rounded values and library versions may differ.

### Download data and run the full analysis

```bash
python code/final_project.py --output results
```

Internet access is required for Yahoo Finance retrieval. Adjusted prices may be revised by the provider; use the archived data to reproduce the submitted results as closely as possible.

If the script and requirements file are kept in a flat working directory under the local names `main.py` and `requirements.txt`, use `python main.py --output results` instead.

### Generated outputs

The Python script automatically creates the following files and folders under the selected output directory:

- `data/`: monthly adjusted prices, log returns and simple returns.
- `tables/`: statistical results for RQ1–RQ6.
- `figures/`: visualizations for RQ1–RQ6.
- `data_source.json`: records the input data source.
- `run_summary.json`: records the sample, selected marginals, target return, simulation settings and PCA selections.

Use a fresh output directory for each alternative experiment. The `--demo` option generates synthetic test data and must not be used as empirical evidence.

### Compile the report

From the submission root, use a LaTeX installation that includes the `acmart` document class:

```bash
pdflatex report.tex
pdflatex report.tex
```

Alternatively, upload the archive to Overleaf and select `report.tex` as the main document. The report uses the ACM `sigconf,nonacm` two-column format and references the supplied `images/` directory. It contains the interpretation of the archived results; rerunning the Python script does not automatically update the LaTeX tables or figures.

## 6. Key Findings

- Energy (XLE) exhibits the highest monthly volatility (8.85%) and pronounced heavy tails. AIC selects Student-t marginals for five of the ten sector ETFs.
- At the common target return, P5 achieves the lowest sample monthly volatility (3.35%) and highest monthly Sharpe ratio (0.293), but its gross risky exposure exceeds 300%.
- Tail-risk estimates are sensitive to dependence assumptions. For P5, simulated 95% ES ranges from approximately $5,769 under the Gaussian copula to $9,552 under the Gumbel copula. Mean-variance optimality does not guarantee low tail risk.
- Both PCA specifications require two, three and five components to explain at least 70%, 80% and 90% of total variance, respectively. The first three covariance components explain 86.06% of total variance.
- The first covariance principal component accounts for 98.78% of equal-weight portfolio variance, indicating substantial common risk despite sector diversification.
- The five-ETF reduced universe reproduces the full-universe long-only target portfolio in this sample because it retains all three assets with nonzero optimal weights. This is evidence of conditional, rather than universal, asset redundancy.

## 7. Assumptions and Limitations

The analysis uses sample-based estimates and in-sample portfolio optimization. Historical 99% ES is based on very few tail observations, and simulation does not eliminate parameter uncertainty. The exchangeable Clayton, Frank and Gumbel copulas cannot represent pair-specific dependence. Weighted log returns approximate actual portfolio returns; a historical simple-return sensitivity analysis is provided. Transaction costs, short-sale costs and borrowing spreads are not modeled. The PCA factors are extracted from the same sample and do not establish out-of-sample predictive performance.

The copula simulations implement the joint-distribution and inverse-marginal transformation procedure described in the course assignment using Python rather than the R-specific `mvdc()` and `rMvdc()` functions.

## 8. Data Source and References

- Yahoo Finance: <https://finance.yahoo.com/>
- yfinance documentation: <https://ranaroussi.github.io/yfinance/>
- Hammou El Barmi, *Final Project: Portfolio Construction, Dependence, and Risk Analysis*, STAT5261, Fall 2026.
- Course materials on returns, distribution modeling, portfolio selection, CAPM, copulas, factor models, PCA and risk management.
