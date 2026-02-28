from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from market_ai.config import GROQ_API_KEY, PRIMARY_MODEL
from market_ai.graph.state import MarketState
from pydantic import BaseModel, Field
from typing import List

class ScreenOutput(BaseModel):
    suggestions: List[str] = Field(description="List of top 3-5 stock tickers suggested based on the user's intent")
    rationale: str = Field(description="Brief explanation of why these stocks were selected")

def screen_agent(state: MarketState):
    """
    Suggests stocks based on user criteria (sector, market, horizon).
    """
    print("Screen Agent: Finding stock suggestions...")
    llm = ChatGroq(model=PRIMARY_MODEL, api_key=GROQ_API_KEY, temperature=0.2).with_structured_output(ScreenOutput)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert stock screening agent. Your goal is to suggest 3-5 high-potential stocks "
                   "based on the user's request, market, and time horizon. "
                   "If the user asks for 'Indian stocks', suggest top NSE/BSE stocks like INFY, RELIANCE, TCS, HDFCBANK, etc. "
                   "Provide a concise rationale for each."),
        ("user", "Intent: {intent}\nPrompt: {prompt}\nHorizon: {horizon}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "intent": state["intent"].get("intent", "discovery"),
        "prompt": state["user_prompt"],
        "horizon": state["horizon"]
    })
    
    return {
        "suggestions": response.suggestions,
        "decision": {"suggestions": response.suggestions, "rationale": response.rationale}
    }
