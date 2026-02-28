import pandas as pd
import ta
import pandas_ta as pta

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds common technical indicators to the dataframe.
    """
    # Trend Indicators
    df['sma_20'] = ta.trend.sma_indicator(df['Close'], window=20)
    df['sma_50'] = ta.trend.sma_indicator(df['Close'], window=50)
    df['sma_200'] = ta.trend.sma_indicator(df['Close'], window=200)
    
    # Momentum
    df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
    
    # Volatility
    df['bb_high'] = ta.volatility.bollinger_hband(df['Close'])
    df['bb_low'] = ta.volatility.bollinger_lband(df['Close'])
    df['atr'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'])
    
    # MACD
    df['macd'] = ta.trend.macd(df['Close'])
    df['macd_signal'] = ta.trend.macd_signal(df['Close'])
    
    # ATR for volatility regime
    df['volatility'] = df['Close'].pct_change().rolling(window=20).std() * (252**0.5)
    
    return df.dropna()

if __name__ == "__main__":
    # Test with dummy data or real data
    from tools.data_fetcher import fetch_market_data
    df = fetch_market_data("AAPL")
    df_with_ind = add_technical_indicators(df)
    print(df_with_ind[['Close', 'rsi', 'volatility']].tail())
