import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from project root
load_dotenv(BASE_DIR / ".env")

# Knowledge base directory
KNOWLEDGE_BASE_DIR = BASE_DIR / "data" / "knowledge_base"

# Persistent vector database directory
CHROMA_DB_DIR = BASE_DIR / "storage" / "chroma_db"

# LLM configuration
LLM_MODEL = "openai/gpt-oss-20b"

# Embedding configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval configuration
RETRIEVAL_TOP_K = 4

# API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")