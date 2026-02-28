from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from market_ai.config import GROQ_API_KEY, PRIMARY_MODEL
from market_ai.graph.state import MarketState
from pydantic import BaseModel, Field
from typing import List, Optional

class InvestmentIntent(BaseModel):
    intent: str = Field(description="short_term_analysis, long_term_investing, portfolio_review, strategy_backtest, explanation, discovery, or capabilities")
    tickers: List[str] = Field(description="List of stock tickers extracted. Leave empty if a general question or discovery request.")
    horizon: str = Field(default="short", description="Investment horizon (e.g., '5y', 'short term'). Never return 'null'.")
    capital: str = Field(default="0", description="Investment amount as a number string (e.g., '10000'). Never return 'null'.")
    risk_profile: str = Field(default="moderate", description="Risk preference")

def intent_router_agent(state: MarketState):
    """
    Analyzes the user prompt to determine intent and extract key parameters.
    """
    print("Intent Router: Detecting user intent...")
    llm = ChatGroq(model=PRIMARY_MODEL, api_key=GROQ_API_KEY, temperature=0).with_structured_output(InvestmentIntent)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI investment router. Your job is to classify the user's request "
                   "and extract key information like ticker symbols, investment horizon, and capital. "
                   "IMPORTANT: For Indian stocks (e.g., INFY, Reliance, HDFC), extract the core symbol. "
                   "If the user says 'NSE' or 'BSE', they likely mean a stock on that exchange (e.g., INFY). "
                   "If multiple tickers are mentioned, list them all. "
                   "STRICT RULES: \n"
                   "1. Capital must be a number string (e.g., '100000'). NEVER return 'null' or literal 'None'.\n"
                   "2. Horizon should be a simple string (e.g., '5y'). NEVER return 'null'.\n"
                   "3. If no ticker is found, return an empty list [], not 'null'."),
        ("user", "{prompt}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"prompt": state["user_prompt"]})
    
    # Update state with extracted info
    tickers = response.tickers
    
    # Handle fallbacks more intelligently
    if not tickers:
        if response.intent in ["discovery", "explanation", "capabilities"]:
            ticker = "" # No specific ticker for these intents
        else:
            ticker = "AAPL" # Default fallback for analysis if none found
    else:
        ticker = tickers[0]
    
    # Safe numeric conversion
    try:
        raw_capital = response.capital if response.capital and response.capital.lower() != "null" else "0"
        capital = float(raw_capital.replace(",", "").replace("$", ""))
    except:
        capital = 0.0

    return {
        "intent": response.dict(),
        "tickers": tickers,
        "ticker": ticker,
        "horizon": response.horizon if response.horizon and response.horizon.lower() != "null" else "short",
        "capital": capital,
        "suggestions": [] # Clear previous suggestions
    }
