import pandas as pd
import numpy as np

import sys
import io
# Silence defeatbeta welcome ascii
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()
from defeatbeta_api.data.ticker import Ticker
import yfinance as yf
sys.stdout = old_stdout
sys.stderr = old_stderr

def get_adjusted_close(ticker_symbol: str) -> pd.DataFrame:
    '''Fetch raw prices, dividends, and splits from defeatbeta-api and compute Adjusted Close.'''
    t = Ticker(ticker_symbol)
    df_price = t.price()
    if df_price.empty:
        return pd.DataFrame()
        
    df_price['Date'] = pd.to_datetime(df_price['report_date'])
    df_price.set_index('Date', inplace=True)
    df_price['close'] = pd.to_numeric(df_price['close'], errors='coerce')
    df_price.sort_index(inplace=True)
    
    try:
        df_div = t.dividends()
        df_div['Date'] = pd.to_datetime(df_div['report_date'])
        df_div.set_index('Date', inplace=True)
        df_div['amount'] = pd.to_numeric(df_div['amount'], errors='coerce')
    except:
        df_div = pd.DataFrame()
        
    try:
        df_splits = t.splits()
        df_splits['Date'] = pd.to_datetime(df_splits['report_date'])
        df_splits.set_index('Date', inplace=True)
        
        # Parse split_factor e.g. "2:1" -> multiplier 0.5 because 1 old share became 2 new shares. 
        # Price needs to drop by half. So old prices must be multiplied by 0.5.
        # DefeatBeta returns strings like '2:1'. Formula: New/Old.
        def parse_split(x):
            try:
                parts = str(x).split(':')
                return float(parts[1]) / float(parts[0]) # if 2:1, multiplier = 1/2 = 0.5
            except:
                return 1.0
        df_splits['multiplier'] = df_splits['split_factor'].apply(parse_split)
    except:
        df_splits = pd.DataFrame()
        
    # We must iterate BACKWARDS from the most recent date to the oldest date to calculate the accumulated adjustment factor.
    # Start factor = 1.0
    adj_factor = pd.Series(1.0, index=df_price.index)
    
    # We will accumulate the multiplier moving backward
    current_factor = 1.0
    
    # We combine splits and dividends into a single events dataframe for easier processing
    events = pd.DataFrame(index=df_price.index)
    events['div'] = 0.0
    events['split'] = 1.0
    
    if not df_div.empty:
        events['div'] = df_div['amount']
        events['div'] = events['div'].fillna(0.0)
        
    if not df_splits.empty:
        events['split'] = df_splits['multiplier']
        events['split'] = events['split'].fillna(1.0)
        
    # Standard CRSP adjustment: 
    # For a dividend ex-date t, the multiplier applied to t-1 and prior is: (Close_{t-1} - Div_t) / Close_{t-1}
    # Wait, the exact standard is usually applied relative to the closing price *on the day before ex-date*.
    
    reversed_idx = df_price.index[::-1]
    
    for i in range(len(reversed_idx) - 1):
        dt = reversed_idx[i]         # Today
        dt_prev = reversed_idx[i+1]  # Yesterday
        
        # Did a split happen today?
        sp_mult = events.loc[dt, 'split']
        if sp_mult != 1.0:
            current_factor *= sp_mult
            
        # Did a dividend happen today?
        div_amt = events.loc[dt, 'div']
        if div_amt > 0:
            prev_close = df_price.loc[dt_prev, 'close']
            if prev_close > 0:
                current_factor *= (1.0 - (div_amt / prev_close))
                
        # The factor calculated from today's events applies to yesterday (and all days prior)
        adj_factor.loc[dt_prev] = current_factor

    df_price['adjclose_computed'] = df_price['close'] * adj_factor
    return df_price[['close', 'adjclose_computed']]

def main():
    print("Calculating Custom DefeatBeta Adjusted Closes for QQQ...")
    df_db = get_adjusted_close('QQQ')
    
    print("\nFetching equivalent from YFinance...")
    df_yf = yf.download('QQQ', start='2000-01-01', auto_adjust=True)
    if isinstance(df_yf.columns, pd.MultiIndex):
        df_yf = df_yf.xs('QQQ', level=1, axis=1, drop_level=True) if 'QQQ' in df_yf.columns.get_level_values(1) else df_yf
        df_yf.columns = df_yf.columns.get_level_values(0)
    
    df_yf = df_yf[['Close']].copy()
    df_yf.rename(columns={'Close': 'adjclose_yf'}, inplace=True)
    
    # Merge
    merged = pd.merge(df_db, df_yf, left_index=True, right_index=True, how='inner')
    
    # Trim to 2018 onwards to match the A-RVol simulation testing period
    merged = merged[merged.index >= '2018-01-01']
    
    merged['diff_pct_raw'] = (merged['close'] - merged['adjclose_yf']).abs() / merged['adjclose_yf'] * 100
    merged['diff_pct_adjusted'] = (merged['adjclose_computed'] - merged['adjclose_yf']).abs() / merged['adjclose_yf'] * 100
    
    print("\n=== COMPARISON SINCE 2018 (Overlapping Days Only) ===")
    print(f"Total overlapping days matched: {len(merged)}")
    print(f"Average Diff before adjustment (Raw vs YF):      {merged['diff_pct_raw'].mean():.4f}%")
    print(f"Average Diff AFTER adjustment  (Computed vs YF): {merged['diff_pct_adjusted'].mean():.4f}%")
    print(f"Max Diff AFTER adjustment:                       {merged['diff_pct_adjusted'].max():.4f}%")
    
    print("\nSample (Last 5 overriding days before it cuts off):")
    print(merged[['close', 'adjclose_computed', 'adjclose_yf']].tail(5))

    
if __name__ == '__main__':
    main()
