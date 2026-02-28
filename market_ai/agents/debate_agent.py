import json
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from market_ai.config import GROQ_API_KEY, PRIMARY_MODEL, TECH_ANAL_MODEL
from market_ai.graph.state import MarketState
from pydantic import BaseModel, Field

class DebateMemberOutput(BaseModel):
    stance: str = Field(description="APPROVE, REJECT, ACCUMULATE, or HOLD")
    probability_success: float = Field(description="Probability of success (0.0 to 1.0)")
    argument: str = Field(description="The core argument for the stance")

class ConsensusOutput(BaseModel):
    final_status: str = Field(description="APPROVED, HOLD, AVOID, or ACCUMULATE")
    consensus_score: float = Field(description="Final balanced confidence score")
    summary: str = Field(description="Summary of the debate findings")

def debate_agent(state: MarketState):
    """
    Runs a debate between Technical, Fundamental, Risk, and Macro analysts.
    """
    llm = ChatGroq(model=PRIMARY_MODEL, api_key=GROQ_API_KEY, temperature=0.5)
    
    strategy = state["strategy"]
    metrics = state["backtest_metrics"]
    intent = state.get("intent", {}).get("intent", "short_term_analysis")
    
    # Perspectives based on intent
    if intent == "long_term_investing":
        perspectives = ["Fundamental Analyst", "Risk Analyst", "Macro Analyst"]
    else:
        perspectives = ["Technical Analyst", "Fundamental Analyst", "Risk Analyst"]
    debate_results = []
    
    for p in perspectives:
        member_llm = llm.with_structured_output(DebateMemberOutput)
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"You are a {p}. Argue for or against the proposed strategy based on historical metrics."),
            ("user", "Strategy: {strategy}\nMetrics: {metrics}")
        ])
        chain = prompt | member_llm
        res = chain.invoke({"strategy": strategy, "metrics": metrics})
        debate_results.append(res.dict())
        
    # Reflection / Consensus
    reflect_llm = llm.with_structured_output(ConsensusOutput)
    reflect_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are the Reflection Agent. Review the following arguments from 3 specialists "
                   "and decide on the final approval status and a balanced confidence score (0.0 to 1.0).\n\n"
                   "GUIDELINES:\n"
                   "1. APPROVED: Strong consensus and high confidence (>0.75).\n"
                   "2. ACCUMULATE: Positive outlook but suggest gradual entry (0.65 - 0.75).\n"
                   "3. HOLD: Mixed signals or neutral outlook (0.50 - 0.65). Use this instead of AVOID if the situation isn't strictly negative.\n"
                   "4. AVOID: Strong consensus to stay away (<0.50) OR high-risk warning from Risk Analyst.\n\n"
                   "Confidence score should reflect your certainty in the verdict."),
        ("user", "Specialist Arguments: {arguments}")
    ])
    
    reflect_chain = reflect_prompt | reflect_llm
    consensus = reflect_chain.invoke({"arguments": json.dumps(debate_results)})
    
    return {
        "debate_output": {"members": debate_results, "consensus": consensus.dict()},
        "confidence": consensus.consensus_score,
        "decision": {
            **state.get("decision", {}),
            "approval_status": consensus.final_status
        }
    }

