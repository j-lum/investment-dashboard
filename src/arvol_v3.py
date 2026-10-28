import pandas as pd
import numpy as np
import os
import sys
import yfinance as yf

if sys.stdout.encoding.lower() != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Import defeatbeta gracefully
import io as builtin_io
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = builtin_io.StringIO()
sys.stderr = builtin_io.StringIO()
try:
    from defeatbeta_api.data.ticker import Ticker
except ImportError:
    Ticker = None
sys.stdout = old_stdout
sys.stderr = old_stderr

def fetch_history(ticker_symbol):
    df = pd.DataFrame()
    if Ticker is not None:
        try:
            t = Ticker(ticker_symbol)
            df = t.price()
            if not df.empty:
                df['Date'] = pd.to_datetime(df['report_date'])
                df.set_index('Date', inplace=True)
                for c in ['open', 'close', 'high', 'low', 'volume']:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors='coerce')
                
                df = df[['close']].sort_index()
                # Ensure data goes all the way back to 2018
                if df.index.min() <= pd.to_datetime('2018-12-31') and len(df) > 0:
                    print(f"  Got {ticker_symbol} from defeatbeta-api")
                    return df
        except Exception as e:
            pass
            
    # Fallback to yfinance
    print(f"  Falling back to yfinance for {ticker_symbol}")
    try:
        ydf = yf.download(ticker_symbol, start='2018-01-01', auto_adjust=True)
        if not ydf.empty:
            df = pd.DataFrame()
            df['close'] = ydf['Close']
            return df
    except:
        pass
    return pd.DataFrame()

def main():
    print("Fetching data from defeatbeta-api (with yfinance fallback)...")
    tickers = ['QQQ', 'SPY', 'HYG', 'LQD', 'TLT', 'GLD', 'XLU', 'XLE']
    data = {}
    for tk in tickers:
        df = fetch_history(tk)
        if not df.empty:
            data[tk] = df

    # Combine closes
    closes = pd.DataFrame({tk: data[tk]['close'] for tk in tickers if tk in data})
    closes = closes[closes.index >= '2018-01-01'].copy()
    
    # Forward fill missing days since bonds/gold might have slight calendar diffs
    closes.ffill(inplace=True)
    closes.dropna(inplace=True)

    if closes.empty:
        print("Data is empty. Exiting.")
        return

    print(f"Loaded {len(closes)} trading sessions from {closes.index.min().strftime('%Y-%m-%d')} to {closes.index.max().strftime('%Y-%m-%d')}.")

    # 4.1 RVol
    qqq_log_ret = np.log(closes['QQQ'] / closes['QQQ'].shift(1))
    rvol = qqq_log_ret.rolling(15).std(ddof=1) * np.sqrt(252) * 100

    # 4.2 Volatility Ratio (VR)
    vr = rvol / rvol.rolling(252).mean()

    # 4.3 SPY trend
    spy_sma200 = closes['SPY'].rolling(200).mean()
    spy_dist = (closes['SPY'] / spy_sma200 - 1) * 100

    # 4.4 Credit stress
    credit_ratio = closes['HYG'] / closes['LQD']
    credit_change = (credit_ratio / credit_ratio.shift(20) - 1) * 100

    # 4.5 Donchian break
    qqq_40d_low = closes['QQQ'].shift(1).rolling(40).min()
    donchian_break = (closes['QQQ'] <= qqq_40d_low) & (rvol >= 20.0)

    # 4.7 Defensive sleeve rankings
    def_assets = ['TLT', 'GLD', 'XLU', 'XLE']
    defensive_choice = pd.Series('BIL', index=closes.index)
    
    for i in range(90, len(closes)):
        best_asset = 'BIL' 
        highest_90d_mom = -999.0
        
        for asset in def_assets:
            close_p = closes[asset].iloc[i]
            mom_90 = (close_p / closes[asset].iloc[i-90] - 1) * 100
            mom_30 = (close_p / closes[asset].iloc[i-30] - 1) * 100
            sma_50 = closes[asset].iloc[i-50:i+1].mean()
            extension = (close_p / sma_50 - 1) * 100
            
            if mom_90 > 0 and mom_30 > 0 and extension < 15.0:
                if mom_90 > highest_90d_mom:
                    highest_90d_mom = mom_90
                    best_asset = asset
        defensive_choice.iloc[i] = best_asset

    # State Machine Execution
    states = pd.Series('TQQQ', index=closes.index)
    curr_state = 'TQQQ' 
    donchian_entered_def = False
    def_entry_idx = 0

    start_idx = 267
    for i in range(start_idx, len(closes)):
        _rvol = rvol.iloc[i]
        _vr = vr.iloc[i]
        _spy_dist = spy_dist.iloc[i]
        _credit = credit_change.iloc[i]
        _donchian = donchian_break.iloc[i]
        
        if curr_state == 'TQQQ':
            if _rvol > 18.0 or _vr > 1.25 or _spy_dist < -3.0:
                curr_state = 'QLD'
                
        elif curr_state == 'QLD':
            if _rvol > 36.0 or _vr > 1.40 or _spy_dist < -3.0 or _credit < -4.0 or _donchian:
                curr_state = 'DEF'
                def_entry_idx = i
                donchian_entered_def = _donchian
            elif _rvol < 14.0 and _vr < 0.90 and _spy_dist > 3.0:
                curr_state = 'TQQQ'
                
        elif curr_state == 'DEF':
            gate_bounce_or_timeout = True
            if donchian_entered_def:
                qqq_5d_low = closes['QQQ'].iloc[i-5:i].min() 
                bounce = closes['QQQ'].iloc[i] >= 1.03 * qqq_5d_low
                timeout = (i - def_entry_idx) >= 20
                gate_bounce_or_timeout = bounce or timeout
                
            if _rvol < 25.0 and _vr < 1.10 and _spy_dist > -1.5 and gate_bounce_or_timeout:
                curr_state = 'QLD'
                donchian_entered_def = False
                
        states.iloc[i] = curr_state

    last_date = closes.index[-1].strftime('%Y-%m-%d')
    print("\n" + "="*50)
    print(f"--- A-RVOL v3 DAILY COMMAND DASHBOARD ({last_date}) ---")
    print("="*50)
    print(f"CURRENT TARGET STATE:  {states.iloc[-1]}")
    if states.iloc[-1] == 'DEF':
        print(f"RECOMMENDED DEF ASSET: {defensive_choice.iloc[-1]}")
    print("-"*50)
    
    print("LIVE SIGNALS:")
    print(f"  [4.1] RVol (QQQ 15d vol):      {rvol.iloc[-1]:.2f}%")
    print(f"  [4.2] VR (Vol Ratio):          {vr.iloc[-1]:.2f}")
    print(f"  [4.3] SPY Trend Dist 200d:     {spy_dist.iloc[-1]:.2f}%")
    print(f"  [4.4] Credit Stress (HYG/LQD): {credit_change.iloc[-1]:.2f}%")
    print(f"  [4.5] Donchian Break:          {bool(donchian_break.iloc[-1])}")
    print("-"*50)
    
if __name__ == '__main__':
    main()
