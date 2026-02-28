from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from market_ai.graph.state import MarketState
from market_ai.agents.regime_agent import regime_detection_agent
from market_ai.agents.strategy_agent import strategy_generation_agent
from market_ai.agents.risk_agent import risk_analytics_agent
from market_ai.agents.debate_agent import debate_agent
from market_ai.agents.memory_agent import memory_agent, log_to_memory
from market_ai.agents.feedback_agent import feedback_agent
from market_ai.tools.data_fetcher import fetch_market_data
from market_ai.tools.indicators import add_technical_indicators
from market_ai.config import REGIME_CONFIDENCE_THRESHOLD, STRATEGY_SHARPE_THRESHOLD

from market_ai.agents.intent_router_agent import intent_router_agent
from market_ai.agents.fundamental_agent import fundamental_analysis_agent
from market_ai.agents.screen_agent import screen_agent

def data_preprocessing_node(state: MarketState):
    """Initial node to fetch and process market data."""
    if not state.get("ticker"):
        return {"historical_data": {}} # Skip if no ticker
    
    df = fetch_market_data(state["ticker"])
    df = add_technical_indicators(df)
    # Convert to dict for serialization
    return {"historical_data": df.to_dict(orient="records")}

def create_market_ai_graph():
    workflow = StateGraph(MarketState)

    # 1. Add Nodes
    workflow.add_node("intent_router", intent_router_agent)
    workflow.add_node("data_prep", data_preprocessing_node)
    workflow.add_node("screen", screen_agent)
    workflow.add_node("regime_detection", regime_detection_agent)
    workflow.add_node("fundamental_analysis", fundamental_analysis_agent)
    workflow.add_node("memory_retrieval", memory_agent)
    workflow.add_node("strategy_gen", strategy_generation_agent)
    workflow.add_node("risk_analysis", risk_analytics_agent)
    workflow.add_node("debate", debate_agent)
    workflow.add_node("feedback", feedback_agent)
    workflow.add_node("memory_log", log_to_memory)

    # 2. Add Edges
    workflow.add_edge(START, "intent_router")
    
    def route_after_intent(state: MarketState):
        intent = state.get("intent", {}).get("intent")
        if intent == "discovery":
            return "screen"
        if intent in ["explanation", "capabilities"]:
            return END
        return "data_prep"
    
    workflow.add_conditional_edges("intent_router", route_after_intent, {
        "screen": "screen",
        "data_prep": "data_prep",
        END: END
    })
    
    workflow.add_edge("screen", END)
    workflow.add_edge("data_prep", "regime_detection")
    
    # Conditional Edge: Router logic
    def route_by_intent(state: MarketState):
        intent = state.get("intent", {}).get("intent")
        if intent == "long_term_investing":
            return "fundamental_analysis"
        elif intent == "portfolio_review":
            return "risk_analysis"
        return "memory_retrieval"
    
    workflow.add_conditional_edges("regime_detection", route_by_intent, {
        "fundamental_analysis": "fundamental_analysis",
        "risk_analysis": "risk_analysis",
        "memory_retrieval": "memory_retrieval"
    })
    
    # Branch 1: Long term path
    workflow.add_edge("fundamental_analysis", "memory_retrieval")
    
    # Main path continues
    workflow.add_edge("memory_retrieval", "strategy_gen")
    workflow.add_edge("strategy_gen", "risk_analysis")
    
    # Conditional Edge: Risk validation or debate
    def check_risk_status(state: MarketState):
        intent = state.get("intent", {}).get("intent")
        if intent in ["portfolio_review", "long_term_investing"]:
            return "debate" # Skip strategy validation for non-trading intents
        
        # Strategy quality check
        if state["backtest_metrics"].get("sharpe", 0) < STRATEGY_SHARPE_THRESHOLD:
            return "strategy_gen"
        return "debate"
    
    workflow.add_conditional_edges("risk_analysis", check_risk_status, {
        "strategy_gen": "strategy_gen",
        "debate": "debate"
    })
    
    workflow.add_edge("debate", "feedback")
    workflow.add_edge("feedback", "memory_log")
    workflow.add_edge("memory_log", END)

    # Compile the graph with memory
    return workflow.compile(checkpointer=MemorySaver())

# Instance
app_graph = create_market_ai_graph()
