import yfinance as yf
import pandas as pd
from typing import Tuple

def fetch_market_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Fetches historical market data for a given ticker.
    Includes fallbacks for Indian stocks (.NS, .BO).
    """
    tickers_to_try = [ticker]
    if "." not in ticker:
        tickers_to_try.append(f"{ticker.upper()}.NS")
        tickers_to_try.append(f"{ticker.upper()}.BO")

    for t in tickers_to_try:
        try:
            print(f"Fetching data for {t}...")
            stock = yf.Ticker(t)
            df = stock.history(period=period, interval=interval)
            
            if not df.empty:
                # Clean data
                df = df.dropna()
                if not df.empty:
                    return df
        except Exception as e:
            print(f"Failed to fetch {t}: {str(e)}")
            continue

    raise ValueError(f"No data found for ticker {ticker} or its common variants (.NS, .BO)")

if __name__ == "__main__":
    data = fetch_market_data("AAPL")
    print(data.tail())
