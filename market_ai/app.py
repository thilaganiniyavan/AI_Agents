import sys
import os
import uuid

# Add project root to path
sys.path.append("/home/thilagan/genai-workshop/Agentic_AI")

print("AI: Loading agents and initializing session...")
from market_ai.graph.workflow import app_graph
from langchain_core.messages import HumanMessage

def format_response(result):
    """Formats the LangGraph output into a beautiful CLI display."""
    intent_data = result.get("intent", {})
    intent_name = intent_data.get("intent", "Analysis")
    ticker = result.get("ticker", "General")
    
    print("\n" + "="*40)
    print(f"{intent_name.replace('_', ' ').upper()}: {ticker if ticker else 'General'}")
    print("-" * 40)
    
    if intent_name == "discovery":
        screen_data = result.get("decision", {})
        suggestions = screen_data.get("suggestions", [])
        print(f"I found some stocks you might be interested in:")
        for s in suggestions:
            print(f" - ${s}")
        print(f"\nRationale: {screen_data.get('rationale', 'N/A')}")
        print("=" * 40 + "\n")
        return

    if intent_name == "capabilities":
        print("I am a Multi-Agent Market Intelligence System.")
        print("My capabilities include:")
        print(" - Real-time technical analysis for US & Indian stocks")
        print(" - Long-term fundamental stability evaluation")
        print(" - Risk-adjusted position sizing and backtesting")
        print(" - Stock discovery and intelligent screening")
        print(" - Multi-agent debate to reach balanced verdicts")
        print("=" * 40 + "\n")
        return

    if intent_name == "explanation":
        debate = result.get("debate_output", {})
        print(f"Detailed Explanation:\n{debate.get('consensus', {}).get('rationale', 'No explanation available.')}")
        print("=" * 40 + "\n")
        return

    if intent_name == "long_term_investing":
        fund = result.get("fundamentals", {})
        print(f"Fundamental Strength: {fund.get('growth_strength', 'N/A').capitalize()}")
        print(f"Valuation: {fund.get('valuation_status', 'N/A').capitalize()}")
        print(f"Debt Risk: {fund.get('debt_risk', 'N/A').capitalize()}")
        print(f"Outlook: {fund.get('long_term_outlook', 'N/A').capitalize()}")
        print(f"\nRationale: {fund.get('rationale', 'N/A')[:250]}...")
    
    strategy = result.get("strategy", {})
    print(f"\nSuggested Strategy: {strategy.get('strategy_type', 'N/A')}")
    print(f"Entry/Accumulation: {strategy.get('entry_rules', 'N/A')}")
    
    decision = result.get("decision", {})
    debate = result.get("debate_output", {}).get("consensus", {})
    print(f"\nVerdict: {debate.get('final_status', 'N/A')}")
    print(f"Confidence: {debate.get('consensus_score', '0.0')}")
    print(f"Suggested Allocation: {decision.get('position_size', 'N/A')}")
    print("=" * 40 + "\n")

def main():
    print("\n📈 Market AI Assistant Ready. (Type 'exit' to quit)")
    
    # Persistent session
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
                
            print("AI: Processing your request...")
            
            # Run the graph
            inputs = {
                "user_prompt": user_input,
                "messages": [HumanMessage(content=user_input)]
            }
            
            # We use stream or invoke. For CLI, invoke is simpler for final output.
            result = app_graph.invoke(inputs, config)
            
            # Format and display
            format_response(result)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"AI: Error encountered: {e}")

if __name__ == "__main__":
    # Add project root to path
    sys.path.append("/home/thilagan/genai-workshop/Agentic_AI")
    main()
