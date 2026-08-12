import pytest
import numpy as np
import pandas as pd
from src.strategy import donchian_breakout
from src.backtest import signal_returns, performance_metrics

@pytest.fixture
def sample_ohlc_data():
    """Creates a dummy OHLC dataset with an obvious breakout."""
    dates = pd.date_range(start="2020-01-01", periods=50)
    # 40 days of flat prices, followed by a sudden breakout
    close = np.array([100.0]*40 + [102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0, 118.0, 120.0])
    high = close + 0.5
    low = close - 0.5
    op = close - 0.2
    df = pd.DataFrame({'open': op, 'high': high, 'low': low, 'close': close}, index=dates)
    return df

def test_donchian_breakout_signal_generation(sample_ohlc_data):
    """Test that signals are generated correctly and forward-filled."""
    df = donchian_breakout(sample_ohlc_data.copy(), lookback=10)
    
    assert 'signal' in df.columns
    assert 'upper' in df.columns
    assert 'lower' in df.columns
    
    # Because price breaks out heavily on day 41, it should trigger a 1 (Long)
    # and forward fill to the end
    assert df['signal'].iloc[-1] == 1.0
    
    # Ensure no look-ahead bias (upper band uses shifted data, so it's NaN for the first few rows)
    assert pd.isna(df['upper'].iloc[0])

def test_signal_returns_calculates_costs(sample_ohlc_data):
    """Test that transaction costs and returns are calculated properly."""
    df = donchian_breakout(sample_ohlc_data.copy(), lookback=10)
    
    # Apply futures params (using generic values)
    df = signal_returns(df, commission_per_round_turn=2.0, slippage_ticks=1.0, 
                        tick_size=0.01, tick_value=10.0, annual_roll_yield=0.0)
                        
    assert 'daily_strategy_return' in df.columns
    assert 'cumulative_equity_curve' in df.columns
    
    # Ensure the cumulative equity curve was calculated successfully for the breakout period.
    assert not df['cumulative_equity_curve'].isnull().all()

def test_performance_metrics_handles_nan():
    """Test that performance metrics function doesn't crash on empty/NaN data."""
    empty_series = pd.Series([], dtype=float)
    metrics = performance_metrics(empty_series)
    
    # Should return NaNs gracefully instead of crashing
    assert np.isnan(metrics["Sharpe Ratio"])