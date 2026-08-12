# 3-Month Euribor (LEU) Donchian Breakout

While the Donchian breakout is a classic systematic rule, the primary focus of this project is on **statistical rigor**. The pipeline enforces strict look-ahead prevention, models realistic STIR futures microstructure, and utilises Monte Carlo permutation testing to eliminate data snooping bias.

## Key Features

- **STIR Futures Microstructure Modelling:** Replaces naive flat fees with a realistic tick-based commission and slippage model (0.005 tick size, $12.50 tick value) and accurately applies a 0.0% roll yield, reflecting the zero-cost carry environment of 3-Month Euribor futures during the ZIRP era.
- **Weekend-Preserving Permutations:** A custom Monte Carlo permutation engine that preserves intrabar volatility, fat tails, and explicitly isolates and shuffles weekend gaps (Friday close $\to$ Monday open) independently from weekday overnight gaps.
- **Expanding Walk-Forward:** Re-optimises the lookback parameter monthly using an expanding training window, preserving long-term macroeconomic regime context.
- **"Fair Competition" Optimisation:** Forces 1,000 synthetic noise datasets through the exact same 6-value optimisation grid as the real data, generating a mathematically pure null distribution to calculate true p-values.

## Repository Structure

```text
leu-donchian/
│
├── FULL_REPORT.ipynb           # Full research report
├── README.md                   
├── pyproject.toml              
├── config.yaml                 # Parameters (data path, futures costs, grids)
│
├── data/
│   └── raw/
│       └── &LEU_CCB.csv        # Back-adjusted continuous Euribor data (1999-2016)
│
├── src/
│   ├── data.py                 # CSV ingestion & robust NaN/negative price cleaning
│   ├── strategy.py             # Donchian signal generation (High/Low channels)
│   ├── backtest.py             # Futures returns, tick costs, roll yield, and metric calculations
│   └── validation.py           # Permutation engine & expanding walk-forward logic
│
├── scripts/
│   └── run_research.py         # Main research script
│
├── tests/
│   ├── test_core.py            # Tests signal logic, costs, and NaN safeguards
│   └── test_validation.py      # Tests permutation integrity and walk-forward edge cases
│
└── reports/
    ├── figures/                # Histograms & equity curves
    ├── archived/               # Results from my run, used in FULL_REPORT
    └── research_summary.md     # Overview of metrics & p-values
```

## Setup & Execution

### 1. Environment Setup
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
python3 -m pip install -e '.[test]'
```

### 2. Run Tests
```bash
pytest
```

### 3. Execute the Research Pipeline
Run the main script to execute the full optimization, permutation testing, and report generation:
```bash
python3 -m scripts.run_research
python3 -m scrips.run_benchmark
```

## Outputs

Upon completion, the pipeline generates:

1. **`reports/research_summary.md`**: A comprehensive markdown file containing IS/OOS performance metrics (Sharpe, Sortino, Profit Factor, Max Drawdown, Annualized Return) and statistical p-values.
2. **`reports/figures/`**: Four visualizations:
   - IS Sharpe Distribution (Real vs. Permutations)
   - IS Equity Curves (Real vs. Permutation cloud)
   - OOS Sharpe Distribution (Real vs. Permutations)
   - OOS Equity Curves (Real vs. Permutation cloud)

## Configuration

All research parameters can be adjusted in `config.yaml`:

```yaml
futures_params:
  commission_per_round_turn: 2.04  # $ round-turn (exchange + FCM)
  slippage_ticks: 1.0             # 1 tick of slippage per side
  tick_size: 0.005                # LEU half-basis point increment
  tick_value: 12.50               # $12.50 per tick
  annual_roll_yield: 0.0          # 0% roll yield for STIRs

optimization:
  lookback_grid: [10, 20, 50, 100, 150, 200]

# If you are testing it out, 1000 permutations will take about 20-30 min 
# Main bottleneck is walk_forward_runs due to expanding window iterations
# Recommended settings is (1000, 200) for lightweight testing. 
permutation:             
  in_sample_runs: 1000          
  walk_forward_runs: 1000