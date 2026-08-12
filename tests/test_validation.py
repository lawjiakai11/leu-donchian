import pytest
import numpy as np
import pandas as pd
from src.validation import optimize_lookback, walk_forward, permute_ohlc

@pytest.fixture
def bad_ohlc_data():
    """Creates data with zeros and NaNs to test cleaning logic."""
    dates = pd.date_range(start="2020-01-01", periods=100)
    close = np.linspace(100, 110, 100)
    # Inject some bad data
    close[10:15] = 0
    close[20:25] = -5
    close[30:35] = np.nan
    
    df = pd.DataFrame({
        'open': close, 
        'high': close + 1, 
        'low': close - 1, 
        'close': close
    }, index=dates)
    return df

@pytest.fixture
def clean_ohlc_data():
    dates = pd.date_range(start="2015-01-01", periods=300)
    close = np.linspace(100, 120, 300) + np.random.normal(0, 0.5, 300)
    df = pd.DataFrame({
        'open': close, 'high': close + 1, 'low': close - 1, 'close': close
    }, index=dates)
    return df

def test_permute_ohlc_cleans_data(bad_ohlc_data):
    """Test that the permutation engine removes zeros/negatives before taking logs."""
    permuted = permute_ohlc(bad_ohlc_data)
    
    assert not permuted.isnull().values.any()
    assert (permuted.values > 0).all()

def test_optimize_lookback_handles_nan(bad_ohlc_data):
    """Test that optimization doesn't crash if data produces NaN Sharpe."""
    fee_params = {
        'commission_per_round_turn': 2.0, 'slippage_ticks': 1.0,
        'tick_size': 0.01, 'tick_value': 10.0, 'annual_roll_yield': 0.0
    }
    grid = [10, 20, 50]
    
    # If this doesn't crash with a TypeError, the NaN safeguard works
    best_lookback, best_sharpe = optimize_lookback(bad_ohlc_data, grid, fee_params)
    
    assert best_lookback in grid
    # If all data was bad, sharpe might be -inf, but it shouldn't crash
    assert best_sharpe == -np.inf or isinstance(best_sharpe, float)

def test_walk_forward_no_nan_on_last_day(clean_ohlc_data):
    """Test that the walk-forward function prevents NaNs on the last OOS day."""
    fee_params = {
        'commission_per_round_turn': 2.0, 'slippage_ticks': 1.0,
        'tick_size': 0.01, 'tick_value': 10.0, 'annual_roll_yield': 0.0
    }
    grid = [10, 20, 30]
    
    # Split into IS and OOS
    df_is = clean_ohlc_data.iloc[:200]
    df_oos = clean_ohlc_data.iloc[200:]
    
    results = walk_forward(df_is, df_oos, grid, fee_params)
    
    # Because signal_returns now fills the last day's return with 0.0, 
    # the last day should NOT be NaN.
    assert 'daily_strategy_return' in results.columns
    assert not pd.isna(results['daily_strategy_return'].iloc[-1])