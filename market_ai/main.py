import sys
import os
import json

# Add project root to sys.path
sys.path.append("/home/thilagan/genai-workshop")

from market_ai.graph.workflow import app_graph
from market_ai.config import DEFAULT_TICKER

def run_system(ticker: str):
    print(f"\n{'#'*30}")
    print(f"### RUNNING MARKET AI: {ticker} ###")
    print(f"{'#'*30}\n")
    
    config = {"configurable": {"thread_id": f"market_session_{ticker}"}}
    inputs = {"ticker": ticker, "messages": []}
    
    try:
        # Running the graph
        result = app_graph.invoke(inputs, config)
        
        # Output final result in structured format
        decision = result.get("decision", {})
        final_output = {
            "ticker": result.get("ticker"),
            "regime": result.get("regime", {}).get("regime"),
            "strategy_type": result.get("strategy", {}).get("strategy_type"),
            "entry": result.get("strategy", {}).get("entry_rules"),
            "stop_loss": result.get("strategy", {}).get("stop_loss"),
            "take_profit": result.get("strategy", {}).get("take_profit"),
            "position_size": decision.get("position_size"),
            "risk_score": decision.get("risk_score"),
            "confidence_score": result.get("confidence"),
            "approval_status": decision.get("approval_status")
        }
        
        print("\n--- FINAL STRATEGY OUTPUT ---")
        print(json.dumps(final_output, indent=2))
        print("-----------------------------\n")
        
    except Exception as e:
        print(f"Error executing system: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TICKER
    run_system(ticker)
