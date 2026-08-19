import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "University-details"
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"

# --- LLM Provider ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" or "groq"

# Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Derived: whichever model is active
CHAT_MODEL = GROQ_MODEL if LLM_PROVIDER == "groq" else OLLAMA_CHAT_MODEL

# Chunking
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# Retrieval
RETRIEVER_K = 6

# OCR: pages with fewer text chars than this get rendered + OCR'd
OCR_MIN_TEXT_CHARS = 50

# University folder -> display name
UNIVERSITY_NAMES = {
    "BAU": "Beirut Arab University",
    "BOU": "University of Balamand",
    "LAU": "Lebanese American University",
    "LIU": "Lebanese International University",
    "USJ": "Universite Saint-Joseph",
}

# Aliases so queries like "UOB" or "Balamand" match the canonical code
UNIVERSITY_ALIASES = {
    "BAU": ["beirut arab university", "bau"],
    "BOU": ["balamand", "uob", "university of balamand"],
    "LAU": ["lebanese american university", "lau"],
    "LIU": ["lebanese international university", "liu"],
    "USJ": ["saint-joseph", "saint joseph", "st. joseph", "usj", "university of saint joseph"],
}
