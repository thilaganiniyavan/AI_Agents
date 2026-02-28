import pandas as pd
import numpy as np
from typing import Dict, Any

def run_backtest(df: pd.DataFrame, strategy: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simulates a strategy on historical data and returns performance metrics.
    Note: Highly simplified for agent evaluation.
    """
    # Initialize values
    capital = 100000.0
    shares = 0
    in_position = False
    equity_curve = []
    
    # Extract strategy rules (example Momentum)
    # Strategy object might look like: {"type": "Momentum", "entry_cond": "rsi > 70", "exit_cond": "rsi < 50"}
    # For now, we'll parse a very basic rule-based logic
    
    for i in range(len(df)):
        price = df['Close'].iloc[i]
        rsi = df['rsi'].iloc[i]
        
        # Simple Logic based on Strategy type
        # In a real system, the agent would output code or a DSL. 
        # Here we mock the execution of the agent's "Momentum" or "Mean Reversion" logic.
        
        if strategy.get("strategy_type") == "Momentum":
            entry_signal = rsi > 60
            exit_signal = rsi < 40
        elif strategy.get("strategy_type") == "Mean Reversion":
            entry_signal = rsi < 30
            exit_signal = rsi > 50
        elif strategy.get("strategy_type") in ["DCA", "Accumulation", "Value"]:
            # Simple DCA: Buy every 20 bars (approx monthly)
            entry_signal = (i % 20 == 0)
            exit_signal = False
        else:
            entry_signal = False
            exit_signal = False
            
        if not in_position and entry_signal:
            shares = capital // price
            capital -= shares * price
            in_position = True
            
        elif in_position and exit_signal:
            capital += shares * price
            shares = 0
            in_position = False
            
        equity_curve.append(capital + (shares * price))
    
    returns = pd.Series(equity_curve).pct_change().dropna()
    
    # Calculate Metrics
    if returns.empty or returns.std() == 0:
        sharpe = 0.0
    else:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
        
    max_drawdown = (pd.Series(equity_curve).cummax() - pd.Series(equity_curve)).max() / pd.Series(equity_curve).cummax().max()
    
    win_rate = (returns > 0).mean()
    
    return {
        "sharpe": float(round(sharpe, 2)),
        "max_drawdown": float(round(max_drawdown, 4)),
        "win_rate": float(round(win_rate, 2)),
        "final_value": float(round(equity_curve[-1], 2)),
        "total_return": float(round((equity_curve[-1] - 100000) / 100000, 4))
    }

if __name__ == "__main__":
    from tools.data_fetcher import fetch_market_data
    from tools.indicators import add_technical_indicators
    
    df = fetch_market_data("AAPL")
    df = add_technical_indicators(df)
    res = run_backtest(df, {"strategy_type": "Momentum"})
    print(res)
