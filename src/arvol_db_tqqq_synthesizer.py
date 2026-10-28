import pandas as pd
import numpy as np
import sys
import io

# Disable defeatbeta welcome ascii
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()
from defeatbeta_api.data.ticker import Ticker
import yfinance as yf
sys.stdout = old_stdout
sys.stderr = old_stderr

def get_adjusted_close(ticker_symbol: str) -> pd.DataFrame:
    t = Ticker(ticker_symbol)
    df_price = t.price()
    if df_price.empty: return pd.DataFrame()
        
    df_price['Date'] = pd.to_datetime(df_price['report_date'])
    df_price.set_index('Date', inplace=True)
    df_price['close'] = pd.to_numeric(df_price['close'], errors='coerce')
    df_price.sort_index(inplace=True)
    
    try:
        df_div = t.dividends()
        df_div['Date'] = pd.to_datetime(df_div['report_date'])
        df_div.set_index('Date', inplace=True)
        df_div['amount'] = pd.to_numeric(df_div['amount'], errors='coerce')
    except: df_div = pd.DataFrame()
        
    try:
        df_splits = t.splits()
        df_splits['Date'] = pd.to_datetime(df_splits['report_date'])
        df_splits.set_index('Date', inplace=True)
        def parse_split(x):
            try: return float(str(x).split(':')[1]) / float(str(x).split(':')[0])
            except: return 1.0
        df_splits['multiplier'] = df_splits['split_factor'].apply(parse_split)
    except: df_splits = pd.DataFrame()
        
    adj_factor = pd.Series(1.0, index=df_price.index)
    current_factor = 1.0
    
    events = pd.DataFrame(index=df_price.index)
    events['div'] = df_div['amount'] if not df_div.empty else 0.0
    events['split'] = df_splits['multiplier'] if not df_splits.empty else 1.0
    events.fillna(value={'div': 0.0, 'split': 1.0}, inplace=True)
        
    reversed_idx = df_price.index[::-1]
    
    for i in range(len(reversed_idx) - 1):
        dt = reversed_idx[i]
        dt_prev = reversed_idx[i+1]
        
        sp_mult = events.loc[dt, 'split']
        if sp_mult != 1.0: current_factor *= sp_mult
            
        div_amt = events.loc[dt, 'div']
        if div_amt > 0:
            prev_close = df_price.loc[dt_prev, 'close']
            if prev_close > 0: current_factor *= (1.0 - (div_amt / prev_close))
                
        adj_factor.loc[dt_prev] = current_factor

    df_price['adjclose_computed'] = df_price['close'] * adj_factor
    return df_price[['adjclose_computed']]


def main():
    print("Fetching DefeatBeta QQQ & Computing Adjusted Prices...")
    db_qqq = get_adjusted_close('QQQ')
    
    print("Fetching dynamic US Treasury yield rates from DefeatBeta...")
    try:
        t = Ticker('QQQ')
        df_yield = t.treasure.daily_treasure_yield()
        df_yield['Date'] = pd.to_datetime(df_yield['report_date'])
        df_yield.set_index('Date', inplace=True)
        # 1-month treasury bill proxy (bc_1month). Use 3-month if 1-month is unavailable. 
        # Convert decimal yield (like 0.05 for 5%) into daily array
        if 'bc_1month' in df_yield.columns:
            yields = df_yield['bc_1month'].fillna(df_yield['bc_3month'])
        else:
            yields = df_yield['bc_3month']
    except Exception as e:
        print("Failed to load treasury yield", e)
        yields = pd.Series(0.0, index=db_qqq.index)
        
    # We must calculate returns BEFORE slicing by date, so that row 0 isn't NaN when sliced
    prices = db_qqq['adjclose_computed']
    df = pd.DataFrame(index=prices.index)
    df['Underlying_Return'] = prices.pct_change()
    
    # Re-index Treasury yields to match the QQQ price days exactly, forward-fill missing days
    df['Yield'] = yields.reindex(df.index).ffill()
    
    # 0.5% bank swap spread added to the risk-free rate, applied across (Leverage - 1) borrowed cash
    # (Borrowing 2x for a 3x leveraged ETF)
    df['Borrow_Cost'] = (df['Yield'] + 0.005) * 2.0 / 252.0
    
    leverage = 3.0
    daily_expense = 0.0095 / 252.0
    
    df['Simulated_Return'] = (leverage * df['Underlying_Return']) - daily_expense - df['Borrow_Cost']
    df.fillna(value={'Simulated_Return': 0.0}, inplace=True)
    
    df['Synthetic_Price'] = 100.0 * (1.0 + df['Simulated_Return']).cumprod()
    
    print("Fetching REAL TQQQ from Yahoo Finance for comparison...")
    yf_tqqq = yf.download('TQQQ', start='2010-02-10', auto_adjust=True)
    if isinstance(yf_tqqq.columns, pd.MultiIndex):
        yf_tqqq = yf_tqqq.xs('TQQQ', level=1, axis=1, drop_level=True) if 'TQQQ' in yf_tqqq.columns.get_level_values(1) else yf_tqqq
        yf_tqqq.columns = yf_tqqq.columns.get_level_values(0)
    yf_tqqq = yf_tqqq[['Close']].rename(columns={'Close': 'actual_tqqq'})
    
    merged = pd.merge(df, yf_tqqq, left_index=True, right_index=True, how='inner')
    merged.dropna(inplace=True)
    
    starting_ratio = merged['actual_tqqq'].iloc[0] / merged['Synthetic_Price'].iloc[0]
    merged['Scaled_Synthetic'] = merged['Synthetic_Price'] * starting_ratio
    
    merged['diff_pct'] = (merged['Scaled_Synthetic'] - merged['actual_tqqq']).abs() / merged['actual_tqqq'] * 100
    
    print("\n=== SYNTHETIC TQQQ (DefeatBeta w/ Dynamic Interest Rates) VS ACTUAL TQQQ ===")
    print(f"Total overlapping days matched: {len(merged)}")
    print(f"Max Divergence     : {merged['diff_pct'].max():.4f} %")
    print(f"Final Day Variance : {merged['diff_pct'].iloc[-1]:.4f} %")
    
    print("\nComparison over time (Snapshot every 3.5 years):")
    indices_to_show = [0, 850, 1700, 2550, len(merged)-1]
    subset = merged.iloc[indices_to_show][['Scaled_Synthetic', 'actual_tqqq', 'diff_pct']]
    subset.index = subset.index.strftime('%Y-%m-%d')
    print(subset)

if __name__ == '__main__':
    main()
