import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from market_ai.config import GROQ_API_KEY, PRIMARY_MODEL, TECH_ANAL_MODEL
from market_ai.graph.state import MarketState
from pydantic import BaseModel, Field
import json

class RegimeOutput(BaseModel):
    regime: str = Field(description="The detected market regime: Bull, Bear, Sideways, High Volatility, Accumulation")
    confidence: float = Field(description="Confidence score for the detection (0.0 to 1.0)")
    rationale: str = Field(description="Brief explanation of the detection")

def regime_detection_agent(state: MarketState):
    """Detects the current market regime using technical indicators."""
    print("Regime Agent: Analyzing market regime...")
    llm = ChatGroq(model=TECH_ANAL_MODEL, api_key=GROQ_API_KEY, temperature=0).with_structured_output(RegimeOutput)
    
    # Convert data back to DataFrame if it's a list of records
    df = pd.DataFrame(state["historical_data"])
    
    # Extract minimal recent data for analysis (last 5 rows, key columns)
    cols = ["Close", "rsi", "macd", "macd_signal", "bb_high", "bb_low"]
    recent_indicators = df[cols].tail(5).to_json(orient="records")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert market analyst. Analyze the provided OHLCV and indicator data "
                   "to classify the current market regime. Focus on trend (SMA), volatility (ATR), and momentum (RSI)."),
        ("user", "Recent market data: {data}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"data": recent_indicators})
    
    return {"regime": response.dict()}
