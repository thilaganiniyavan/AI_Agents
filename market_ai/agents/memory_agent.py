import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from market_ai.config import CHROMA_DB_PATH, EMBEDDING_MODEL
from market_ai.graph.state import MarketState
from langchain_core.documents import Document

_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings

def memory_agent(state: MarketState):
    """
    Retrieves past similar strategies/outcomes.
    """
    print("Memory Agent: Retrieving past market context...")
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=get_embeddings(),
        collection_name="market_memory"
    )
    
    ticker = state["ticker"]
    regime = state.get("regime", {}).get("regime", "Unknown")
    query = f"Strategy for {ticker} in {regime} market"
    
    try:
        similar_docs = vectorstore.similarity_search(query, k=2)
        memory_context = [doc.page_content for doc in similar_docs]
    except Exception as e:
        print(f"Memory Retrieval Warning: {e}")
        memory_context = []
        
    return {"memory_context": memory_context}

def log_to_memory(state: MarketState):
    """
    Utility node to persist the final decision.
    """
    print("Memory Agent: Logging session to persist memory...")
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=get_embeddings(),
        collection_name="market_memory"
    )
    
    ticker = state["ticker"]
    regime = state.get("regime", {}).get("regime", "Unknown")
    strat_type = state.get("strategy", {}).get("strategy_type", "Unknown")
    sharpe = state.get("backtest_metrics", {}).get("sharpe", 0)
    
    doc_content = f"Ticker: {ticker} | Regime: {regime} | Strategy: {strat_type} | Sharpe: {sharpe}"
    
    vectorstore.add_documents([Document(page_content=doc_content, metadata={"ticker": ticker})])
    # IMPORTANT: Nullify historical_data for serialization/checkpointing
    return {**state, "historical_data": None}
