"""Configuration module for Agentic RAG system"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for RAG system"""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    # Model Configuration
    LLM_MODEL = "openai/gpt-oss-120b"        # writes the final answer
    FAST_LLM_MODEL = "openai/gpt-oss-20b"    # query rewrite + rerank (separate Groq quota)
    
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    @classmethod
    def get_embeddings(cls):
        """Initialize and return the embedding model"""
        return HuggingFaceEmbeddings(model_name=cls.EMBEDDING_MODEL)
    
    # Document Processing
  
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # Retrieval: fetch many from FAISS, rerank, send only the best few to the LLM
    FETCH_K = 10
    TOP_K = 5
    PENALTY_BOOST = 1.05   # multiplier on relevance of penalty chunks when the question is about punishment
    ADMIN_PENALTY = 0.8    # multiplier on administrative chunks in that case

    # Conversational memory: number of past turns given to the LLM
    MEMORY_TURNS = 4
    INDEX_PATH = "faiss_index"
    
    # Default URLs
    DATA_DIR = "data"
    
    @classmethod
    def get_llm(cls, model: str = None):
        """Initialize and return a Groq chat model (the answer model by default)"""
        if not cls.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
        os.environ["GROQ_API_KEY"] = cls.GROQ_API_KEY
        return init_chat_model(model or cls.LLM_MODEL, model_provider="groq", temperature=0)

    @classmethod
    def get_fast_llm(cls):
        """Smaller model for the cheap steps (rewrite, rerank)"""
        return cls.get_llm(cls.FAST_LLM_MODEL)