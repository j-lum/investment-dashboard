import pandas as pd
import vectorbt as vbt
import os

def main():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'TQQQ_Extended_History.csv')
    if not os.path.exists(data_path):
        print("Data not found. Run main.py first.")
        return
        
    df = pd.read_csv(data_path, index_col='Date', parse_dates=True)
    price = df['Price']
    
    # 1. Calculate a bunch of independent signals
    print("Calculating signals...")
    
    # Signal 1: Price is above 50-day SMA
    sma50 = vbt.MA.run(price, window=50)
    sig_trend = price > sma50.ma
    
    # Signal 2: RSI is oversold (e.g., crossing above 30, or just staying above a threshold while trending)
    # For a simple voting example: RSI > 50 (momentum is positive)
    rsi = vbt.RSI.run(price, window=14)
    sig_momentum = rsi.rsi > 50
    
    # Signal 3: Short term MA > Long term MA (MACD-style)
    sma20 = vbt.MA.run(price, window=20)
    sig_fast = sma20.ma > sma50.ma
    
    # Signal 4: Price is higher than 10 days ago (Rate of Change)
    sig_roc = price > price.shift(10)
    
    # Signal 5: Low volatility (Price > lower Bollinger Band)
    bbands = vbt.BBANDS.run(price, window=20)
    # The property in vectorbt is typically lower, middle, upper
    sig_vol = price > bbands.lower

    # 2. Sum the signals (Voting Mechanism)
    # Convert booleans to integers (True = 1, False = 0) and sum them up row by row
    total_votes = (
        sig_trend.astype(int) + 
        sig_momentum.astype(int) + 
        sig_fast.astype(int) + 
        sig_roc.astype(int) + 
        sig_vol.astype(int)
    )
    
    TOTAL_SIGNALS = 5
    MAJORITY_THRESHOLD = 3 # 3 out of 5 minimum to enter
    
    # 3. Create Entry and Exit logic
    print("Simulating Portfolio...")
    entries = total_votes >= MAJORITY_THRESHOLD
    
    # Exit when majority of signals are lost
    exits = total_votes < MAJORITY_THRESHOLD
    
    # 4. Run the Backtest
    # We use starting cash of ,000, 0.1% commission, and invest 100% of cash on entry
    pf = vbt.Portfolio.from_signals(
        close=price, 
        entries=entries, 
        exits=exits, 
        init_cash=10000, 
        fees=0.001
    )
    
    # Print the stats
    print("\n--- Strategy Performance (TQQQ Voting Approach) ---")
    print(pf.stats())

if __name__ == '__main__':
    main()
