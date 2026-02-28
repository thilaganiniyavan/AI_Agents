import os
from dotenv import load_dotenv

# Load API keys
load_dotenv() # Loads from the current directory or parent

# LLM Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PRIMARY_MODEL = "llama-3.1-8b-instant"
TECH_ANAL_MODEL = "llama-3.1-8b-instant"

# Market Thresholds
REGIME_CONFIDENCE_THRESHOLD = 0.75
STRATEGY_SHARPE_THRESHOLD = 0.0
MAX_RISK_SCORE = 0.6

# RAG Memory Settings
CHROMA_DB_PATH = "/home/thilagan/genai-workshop/Agentic_AI/market_ai/chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Tool Settings
DEFAULT_TICKER = "AAPL"
LOOKBACK_PERIOD = "2y"
INTERVAL = "1d"
