import pandas as pd
from market_ai.tools.backtester import run_backtest
from market_ai.graph.state import MarketState
import numpy as np

def risk_analytics_agent(state: MarketState):
    """
    Evaluates risk and determines position sizing or portfolio allocation.
    """
    print("Risk Agent: Evaluating risk and sizing...")
    df = pd.DataFrame(state["historical_data"])
    strategy = state["strategy"]
    intent = state.get("intent", {}).get("intent", "short_term_analysis")
    
    # 1. Run Dynamic Backtest or Simulation
    backtest_results = run_backtest(df, strategy)
    
    # 2. Risk Evaluation Mode
    if intent == "long_term_investing":
        # Multi-year simulation logic (mocked)
        portfolio_analysis = {
            "suggested_allocation": "8-12%",
            "sector_concentration": "Low",
            "capital_strategy": "Monthly DCA",
            "drawdown_risk": "Moderate (Max 20% in bear market)"
        }
        risk_score = 0.3 # Lower risk for long-term DCA
        position_size = "10.0%"
    else:
        # Swing Trading Logic
        win_rate = backtest_results["win_rate"]
        loss_rate = 1 - win_rate
        odds = 1.5
        kelly_f = max(0, (win_rate * odds - loss_rate) / odds)
        position_size = f"{round(kelly_f * 100, 2)}%"
        risk_score = round(min(1.0, (backtest_results["max_drawdown"] * 2) + (1 / (backtest_results["sharpe"] + 0.1))), 2)
        portfolio_analysis = {}

    return {
        "backtest_metrics": backtest_results,
        "portfolio_analysis": portfolio_analysis,
        "decision": {
            "risk_score": risk_score,
            "position_size": position_size
        }
    }
