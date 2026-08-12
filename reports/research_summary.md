## Data & Split
- **Dataset:** `data/&LEU_CCB.csv`
- **In-Sample Period:** 1999-01-04 to 2011-12-29
- **Out-of-Sample Period:** 2011-12-30 to 2016-12-30

## Futures Microstructure Parameters
- **Contract Specs:** Tick Size = 0.005, Tick Value = $12.50, Point Value = $2500.00
- **Commission:** $2.04 round-turn per contract
- **Slippage:** 1.0 tick(s) per side ($12.50)
- **Cost per Side:** $13.52
- **Roll Yield:** 0.0% annualized (backwardation (roll gain))

## Optimization Results
- **Optimized Lookback (IS):** 120 days
- **In-Sample Annualized Return:** 0.53%
- **In-Sample Sharpe Ratio:** 1.1523
- **In-Sample Sortino Ratio:** 1.5737
- **In-Sample Profit Factor:** 1.2767
- **In-Sample Max Drawdown:** -0.0081

## Out-of-Sample Performance
- **OOS Annualized Return:** 0.23%
- **OOS Sharpe Ratio:** 1.2824
- **OOS Sortino Ratio:** 1.6103
- **OOS Profit Factor:** 1.2970
- **OOS Max Drawdown:** -0.0023

## Permutation Tests (Weekend-Preserving)
- **In-Sample P-Value:** 0.0000 (Null: Sharpe from 1000 permuted datasets >= real IS Sharpe)
- **Walk-Forward P-Value:** 0.0080 (Null: Sharpe from 1000 permuted WF runs >= real OOS Sharpe)

## Conclusion
The strategy exhibits statistically significant evidence of persistent momentum after accounting for multiple comparisons, futures commissions, slippage, and roll yield.
