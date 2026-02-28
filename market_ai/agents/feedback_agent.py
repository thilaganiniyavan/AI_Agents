from market_ai.graph.state import MarketState

def feedback_agent(state: MarketState):
    """
    Tracks performance and adapts weighting or selection policy.
    Note: Simplified feedback logic for this phase.
    """
    metrics = state["backtest_metrics"]
    decision = state["decision"]
    
    # Logic: If Sharpe is low but approved, reduce overall confidence
    if metrics.get("sharpe", 0) < 1.0 and decision.get("approval_status") == "APPROVED":
        adjusted_confidence = state.get("confidence", 0.5) * 0.8
    else:
        adjusted_confidence = state.get("confidence", 0.5)
        
    return {
        "confidence": round(adjusted_confidence, 2),
        "decision": {
            **decision,
            "feedback_applied": True
        }
    }
