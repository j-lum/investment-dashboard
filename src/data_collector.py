import pandas as pd
import os
import io
import sys

old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()
from defeatbeta_api.data.ticker import Ticker
sys.stdout = old_stdout
sys.stderr = old_stderr

def fetch_data(ticker, start_date=None, end_date=None):
    '''Fetch historical daily data for a given ticker from defeatbeta-api.'''
    print(f'Fetching data for {ticker} from {start_date} to {end_date}...')
    
    t = Ticker(ticker)
    data = t.price()
    
    data['Date'] = pd.to_datetime(data['report_date'])
    data.set_index('Date', inplace=True)
    
    numeric_cols = ['open', 'close', 'high', 'low', 'volume']
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    
    if start_date:
        data = data[data.index >= pd.to_datetime(start_date)]
    if end_date:
        data = data[data.index <= pd.to_datetime(end_date)]
        
    return data

def save_data(data, ticker, output_dir):
    '''Save the DataFrame to a CSV file.'''
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f'{ticker}.csv')
    data.to_csv(filepath)
    print(f'Saved {ticker} data to {filepath}')
