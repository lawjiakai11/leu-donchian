import numpy as np
import pandas as pd

def donchian_breakout(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    # Futures: channel defined by highest high / lowest low over lookback period
    # (classic turtle trader approach — captures true price range including intrabar extremes)
    df["upper"] = df["high"].rolling(lookback - 1).max().shift(1)
    df["lower"] = df["low"].rolling(lookback - 1).min().shift(1)
    df["signal"] = np.nan
    df.loc[df["close"] > df["upper"], "signal"] = 1
    df.loc[df["close"] < df["lower"], "signal"] = -1
    df["signal"] = df["signal"].ffill()
    return df