from typing import TypedDict, List, Annotated
import pandas as pd
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class MarketState(TypedDict):
    # Conversational Inputs
    user_prompt: str
    intent: dict            # {"intent": "long_term_investing", "tickers": ["INFY"], ...}
    
    # Core identifying information
    ticker: str
    tickers: List[str]      # For multi-ticker or portfolio requests
    horizon: str            # "short", "5y", etc.
    capital: float          # Investment amount if provided
    
    # Raw and processed data
    historical_data: Annotated[pd.DataFrame, "Market historical OHLCV data"]
    
    # Multi-agent outputs
    regime: dict            # {"regime": "Bull", "confidence": 0.8}
    strategy: dict          # Short-term or Long-term strategy object
    fundamentals: dict      # Long-term stability metrics and scores
    backtest_metrics: dict  # {"sharpe": 1.5, "max_drawdown": 0.1, ...}
    portfolio_analysis: dict # Suggested allocation and sector warnings
    debate_output: dict     # {"arguments": [...], "consensus": 0.8}
    decision: dict          # Final structured investment recommendation
    suggestions: List[str]  # New: Suggested tickers for discovery intent
    
    # Context and history
    memory_context: list    # Past relevant strategy summaries
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Overall confidence score
    confidence: float
