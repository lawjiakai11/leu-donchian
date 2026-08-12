import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

def signal_returns(
    price_data: pd.DataFrame,
    commission_per_round_turn: float = 2.04,
    slippage_ticks: float = 1.0,
    tick_size: float = 0.25,
    tick_value: float = 12.50,
    annual_roll_yield: float = -0.02,
) -> pd.DataFrame:
    point_value = tick_value / tick_size

    price_data["close"] = pd.to_numeric(price_data["close"], errors='coerce')
    price_data["close"] = price_data["close"].mask(price_data["close"] <= 0).ffill().bfill()

    # 1. Strategy return from session close
    price_data["daily_log_return"] = np.log(price_data["close"]).diff().shift(-1)
    # FIX: Fill the last day's NaN with 0.0 to prevent NaNs in equity curve
    price_data["daily_log_return"] = price_data["daily_log_return"].fillna(0)
    
    price_data["daily_strategy_return"] = price_data["signal"] * price_data["daily_log_return"]

    # 2. Futures Transaction Cost
    cost_per_side = (commission_per_round_turn / 2) + (slippage_ticks * tick_value)
    notional_per_contract = price_data["close"] * point_value
    cost_log_percentage = np.log(1 - cost_per_side / notional_per_contract)
    absolute_position_change = price_data["signal"].diff().abs()
    price_data["daily_strategy_return"] -= absolute_position_change * cost_log_percentage

    # 3. Roll Yield
    daily_roll_yield_log = np.log(1 + annual_roll_yield) / 252
    price_data["daily_strategy_return"] += price_data["signal"] * daily_roll_yield_log

    # Final Net Equity Curve
    price_data["cumulative_equity_curve"] = price_data["daily_strategy_return"].cumsum()
    return price_data

def performance_metrics(price_data: pd.DataFrame, n_bars_in_year: int = 252) -> dict:
    if isinstance(price_data, pd.DataFrame):
        daily_strategy_returns = price_data["daily_strategy_return"]
    else:
        daily_strategy_returns = price_data

    daily_strategy_returns = daily_strategy_returns.replace([np.inf, -np.inf], np.nan).dropna()

    if len(daily_strategy_returns) == 0:
        return {
            "Profit Factor": np.nan, "Annualized Return": np.nan,
            "Sharpe Ratio": np.nan, "Sortino Ratio": np.nan, "Max Drawdown": np.nan
        }

    gross_wins = daily_strategy_returns[daily_strategy_returns > 0].sum()
    gross_losses = daily_strategy_returns[daily_strategy_returns < 0].abs().sum()
    profit_factor = gross_wins / gross_losses if gross_losses != 0 else np.nan

    annualized_log_return = daily_strategy_returns.mean() * n_bars_in_year
    annualized_percentage_return = np.exp(annualized_log_return) - 1

    sharpe_ratio = (
        (daily_strategy_returns.mean() / daily_strategy_returns.std()) * (n_bars_in_year ** 0.5)
        if daily_strategy_returns.std() != 0 else 0.0
    )

    downside_standard_deviation = daily_strategy_returns[daily_strategy_returns < 0].std()
    sortino_ratio = (
        (daily_strategy_returns.mean() / downside_standard_deviation) * (n_bars_in_year ** 0.5)
        if downside_standard_deviation != 0 else 0.0
    )

    equity_curve = daily_strategy_returns.cumsum()
    historical_peak = equity_curve.expanding().max()
    drawdown_from_peak = equity_curve - historical_peak
    maximum_drawdown = drawdown_from_peak.min()

    return {
        "Profit Factor": profit_factor,
        "Annualized Return": annualized_percentage_return,
        "Sharpe Ratio": sharpe_ratio,
        "Sortino Ratio": sortino_ratio,
        "Max Drawdown": maximum_drawdown
    }