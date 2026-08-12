import pandas as pd
import numpy as np

def load_and_split(file_path: str, oos_months: int = 60):
    price_data = pd.read_csv(file_path)

    if 'Unnamed: 0' in price_data.columns:
        price_data = price_data.drop(columns=['Unnamed: 0'])

    price_data.columns = [col.lower().replace(' ', '_') for col in price_data.columns]

    price_data['date'] = pd.to_datetime(price_data['date'])
    price_data = price_data.sort_values('date').set_index('date')
    
    # 1. Force all OHLC columns to be numeric (converts strings to NaN)
    cols = ['open', 'high', 'low', 'close']
    for col in cols:
        price_data[col] = pd.to_numeric(price_data[col], errors='coerce')

    # 2. Replace ANY value <= 0 with NaN
    price_data[cols] = price_data[cols].mask(price_data[cols] <= 0)

    # 3. Forward-fill, then backward-fill (to catch NaNs at the very beginning of the file)
    price_data[cols] = price_data[cols].ffill().bfill()

    # 4. Drop any remaining rows that still have NaN (just in case)
    price_data = price_data.dropna(subset=cols)

    max_date = price_data.index.max()
    oos_start_date = max_date - pd.DateOffset(months=oos_months)

    in_sample_df = price_data[price_data.index < oos_start_date].copy()
    out_of_sample_df = price_data[price_data.index >= oos_start_date].copy()

    if len(out_of_sample_df) == 0 or len(in_sample_df) == 0:
        raise ValueError("Insufficient data history for dynamic split.")

    return in_sample_df, out_of_sample_df