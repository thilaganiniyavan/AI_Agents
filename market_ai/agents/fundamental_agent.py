from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from market_ai.config import GROQ_API_KEY, PRIMARY_MODEL
from market_ai.graph.state import MarketState
from pydantic import BaseModel, Field

class FundamentalOutput(BaseModel):
    fundamental_score: float = Field(description="Overall fundamental strength score (0 to 1)")
    growth_strength: str = Field(description="weak, stable, or strong")
    debt_risk: str = Field(description="low, moderate, or high")
    valuation_status: str = Field(description="undervalued, fair, or overvalued")
    long_term_outlook: str = Field(description="negative, neutral, or positive")
    rationale: str = Field(description="Detailed explanation of the fundamental analysis")

def fundamental_analysis_agent(state: MarketState):
    """
    Performs fundamental analysis for long-term investment horizon.
    """
    print("Fundamental Agent: Analyzing company health...")
    llm = ChatGroq(model=PRIMARY_MODEL, api_key=GROQ_API_KEY, temperature=0.2).with_structured_output(FundamentalOutput)
    
    ticker = state["ticker"]
    # In a real system, we'd fetch balance sheets/income statements here.
    # For this demo, we use the LLM's knowledge + ticker context.
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a fundamental analyst. Evaluate the structural stability and growth "
                   "potential of the given ticker for a long-term horizon ({horizon}). "
                   "Consider revenue growth, debt levels, ROE, and cash flows."),
        ("user", "Analyze Fundamentals for: {ticker}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"ticker": ticker, "horizon": state.get("horizon", "5y")})
    
    return {"fundamentals": response.dict()}
