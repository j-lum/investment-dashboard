import os

project_dir = r'C:\Users\ksg\IdeaProjects\invest'
src_dir = os.path.join(project_dir, 'src')
data_dir = os.path.join(project_dir, 'data')

os.makedirs(src_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

with open(os.path.join(project_dir, 'requirements.txt'), 'w', encoding='utf-8') as f:
    f.write('pandas\nnumpy\nyfinance\nmatplotlib\n')

with open(os.path.join(src_dir, 'data_collector.py'), 'w', encoding='utf-8') as f:
    f.write('''import yfinance as yf
import pandas as pd
import os

def fetch_data(ticker: str, start_date: str, end_date: str = None) -> pd.DataFrame:
    \"\"\"Fetch historical daily data for a given ticker from Yahoo Finance.\"\"\"
    print(f"Fetching data for {ticker} from {start_date} to {end_date or 'today'}...")
    # yfinance version differences handling
    try:
        data = yf.download(ticker, start=start_date, end=end_date, multi_level_index=False)
    except TypeError:
        data = yf.download(ticker, start=start_date, end=end_date)
    return data

def save_data(data: pd.DataFrame, ticker: str, output_dir: str):
    \"\"\"Save the DataFrame to a CSV file.\"\"\"
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{ticker}.csv")
    data.to_csv(filepath)
    print(f"Saved {ticker} data to {filepath}")
''')

with open(os.path.join(src_dir, 'synthetic_generator.py'), 'w', encoding='utf-8') as f:
    f.write('''import pandas as pd
import numpy as np

def generate_synthetic_levered(underlying_data: pd.DataFrame, 
                               leverage: float = 3.0, 
                               expense_ratio: float = 0.0095, 
                               borrow_cost_rate: float = 0.03,
                               price_col: str = 'Close') -> pd.DataFrame:
    \"\"\"Generate synthetic daily leveraged data from the underlying asset.\"\"\"
    
    # Handle both new yfinance MultiIndex and standard flat columns
    if isinstance(underlying_data.columns, pd.MultiIndex):
        prices = underlying_data[price_col].iloc[:, 0] if not underlying_data[price_col].empty else underlying_data[price_col]
    else:
        prices = underlying_data[price_col]
        
    df = pd.DataFrame(index=prices.index)
    df['Underlying_Price'] = prices
    df['Underlying_Return'] = df['Underlying_Price'].pct_change()
    
    trading_days = 252
    daily_expense = expense_ratio / trading_days
    borrow_leverage = max(0, abs(leverage) - 1.0)
    daily_borrow_cost = (borrow_cost_rate * borrow_leverage) / trading_days
    
    df['Simulated_Return'] = (leverage * df['Underlying_Return']) - daily_expense - daily_borrow_cost
    df.loc[df.index[0], 'Simulated_Return'] = 0.0
    
    df['Synthetic_Price'] = 100.0 * (1 + df['Simulated_Return']).cumprod()
    return df

def stitch_real_and_synthetic(synthetic_data: pd.DataFrame, real_data: pd.DataFrame, syn_col: str = 'Synthetic_Price', real_col: str = 'Close') -> pd.DataFrame:
    \"\"\"Combine synthetic and real leveraged historical data.\"\"\"
    
    real_prices = real_data[real_col].iloc[:, 0] if isinstance(real_data.columns, pd.MultiIndex) else real_data[real_col]
    start_real_date = real_prices.index.min()
    first_real_price = real_prices.iloc[0]
    
    # find the overlap in synthetic data
    overlap_idx = synthetic_data.index[synthetic_data.index <= start_real_date]
    if len(overlap_idx) == 0:
        val_at_overlap = synthetic_data[syn_col].iloc[-1]
    else:
        val_at_overlap = synthetic_data.loc[overlap_idx[-1], syn_col]
        
    scaling_factor = first_real_price / val_at_overlap
    scaled_synthetic = synthetic_data[syn_col] * scaling_factor
    
    combined = pd.DataFrame(index=synthetic_data.index)
    combined['Price'] = scaled_synthetic
    
    # For common indexes, update with real prices
    combined.loc[real_prices.index, 'Price'] = real_prices
    
    combined['Is_Synthetic'] = True
    combined.loc[real_prices.index, 'Is_Synthetic'] = False
    
    return combined
''')

with open(os.path.join(src_dir, 'main.py'), 'w', encoding='utf-8') as f:
    f.write('''import os
from data_collector import fetch_data, save_data
from synthetic_generator import generate_synthetic_levered, stitch_real_and_synthetic

def main():
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    
    print("--- QQQ (1x) and TQQQ (3x NASDAQ-100) ---")
    qqq_data = fetch_data("QQQ", start_date="1999-03-10")
    save_data(qqq_data, "QQQ", data_dir)
    
    tqqq_data = fetch_data("TQQQ", start_date="1999-03-10")
    save_data(tqqq_data, "TQQQ", data_dir)
    
    print("\\nGenerating synthetic TQQQ from QQQ before its inception...")
    synthetic_tqqq = generate_synthetic_levered(qqq_data, leverage=3.0)
    
    stitched_tqqq = stitch_real_and_synthetic(synthetic_tqqq, tqqq_data)
    out_path = os.path.join(data_dir, "TQQQ_Extended_History.csv")
    stitched_tqqq.to_csv(out_path)
    print(f"Saved unified extended history for TQQQ to {out_path}")

if __name__ == "__main__":
    main()
''')

print('Project files written.')
