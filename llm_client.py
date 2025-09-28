"""
LLM Client module for interfacing with different language models.
Supports Google Gemini Pro and Ollama local models.
"""

import logging
import os
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logging.warning("Google Generative AI not available. Install with: pip install google-generativeai")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    logging.warning("Requests not available. Install with: pip install requests")

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    @abstractmethod
    def generate_response(self, prompt: str, context: str = "") -> str:
        """Generate a response from the LLM."""
        pass


class GeminiClient(LLMClient):
    """Client for Google Gemini Pro API."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-pro"):
        """
        Initialize Gemini client.
        
        Args:
            api_key: Google API key (if None, will use GOOGLE_API_KEY env var)
            model: Gemini model name
        """
        if not GEMINI_AVAILABLE:
            raise ImportError("Google Generative AI package not available")
        
        self.model_name = model
        api_key = api_key or os.getenv("GOOGLE_API_KEY")
        
        if not api_key:
            raise ValueError("Google API key not provided. Set GOOGLE_API_KEY environment variable or pass api_key parameter")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)
        logger.info(f"Initialized Gemini client with model: {model}")
    
    def generate_response(self, prompt: str, context: str = "") -> str:
        """
        Generate response using Gemini Pro.
        
        Args:
            prompt: User question/prompt
            context: Retrieved context from RAG
            
        Returns:
            Generated response
        """
        full_prompt = self._build_prompt(prompt, context)
        
        try:
            response = self.model.generate_content(full_prompt)
            return response.text
        except Exception as e:
            logger.error(f"Error generating Gemini response: {e}")
            return f"Error generating response: {str(e)}"
    
    def _build_prompt(self, prompt: str, context: str) -> str:
        """Build the full prompt with context."""
        if context:
            return f"""Based on the following context, please answer the question.

Context:
{context}

Question: {prompt}

Please provide a comprehensive answer based on the context provided. If the context doesn't contain enough information to answer the question, please say so."""
        else:
            return prompt


class OllamaClient(LLMClient):
    """Client for Ollama local models."""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "mistral:7b"):
        """
        Initialize Ollama client.
        
        Args:
            base_url: Ollama server URL
            model: Model name (e.g., "mistral:7b", "llama3:8b")
        """
        if not REQUESTS_AVAILABLE:
            raise ImportError("Requests package not available")
        
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.generate_url = f"{self.base_url}/api/generate"
        
        # Test connection
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            logger.info(f"Connected to Ollama server at {base_url}")
        except Exception as e:
            logger.warning(f"Could not connect to Ollama server: {e}")
        
        logger.info(f"Initialized Ollama client with model: {model}")
    
    def generate_response(self, prompt: str, context: str = "") -> str:
        """
        Generate response using Ollama.
        
        Args:
            prompt: User question/prompt
            context: Retrieved context from RAG
            
        Returns:
            Generated response
        """
        full_prompt = self._build_prompt(prompt, context)
        
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False
        }
        
        try:
            response = requests.post(self.generate_url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "No response generated")
            
        except requests.exceptions.Timeout:
            return "Request timed out. Please try again."
        except requests.exceptions.ConnectionError:
            return "Could not connect to Ollama server. Please ensure Ollama is running."
        except Exception as e:
            logger.error(f"Error generating Ollama response: {e}")
            return f"Error generating response: {str(e)}"
    
    def _build_prompt(self, prompt: str, context: str) -> str:
        """Build the full prompt with context."""
        if context:
            return f"""Based on the following context, please answer the question.

Context:
{context}

Question: {prompt}

Please provide a comprehensive answer based on the context provided. If the context doesn't contain enough information to answer the question, please say so."""
        else:
            return prompt


def create_llm_client(mode: str, config: Dict[str, Any]) -> LLMClient:
    """
    Factory function to create LLM client based on mode.
    
    Args:
        mode: Either "gemini" or "ollama"
        config: Configuration dictionary
        
    Returns:
        LLM client instance
    """
    if mode == "gemini":
        gemini_config = config.get("gemini", {})
        return GeminiClient(
            api_key=gemini_config.get("api_key"),
            model=gemini_config.get("model", "gemini-pro")
        )
    elif mode == "ollama":
        ollama_config = config.get("ollama", {})
        return OllamaClient(
            base_url=ollama_config.get("base_url", "http://localhost:11434"),
            model=ollama_config.get("model", "mistral:7b")
        )
    else:
        raise ValueError(f"Unsupported LLM mode: {mode}. Use 'gemini' or 'ollama'")


def list_gemini_models(api_key: Optional[str] = None) -> None:
    """
    List available Gemini models.
    
    Args:
        api_key: Google API key (if None, will use GOOGLE_API_KEY env var)
    """
    if not GEMINI_AVAILABLE:
        print("❌ Google Generative AI package not available")
        return
    
    api_key = api_key or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ Google API key not provided")
        return
    
    try:
        genai.configure(api_key=api_key)
        models = genai.list_models()
        
        print("📋 Available Gemini Models:")
        print("-" * 50)
        
        for model in models:
            # Check if model supports generateContent
            supported_methods = [method.name for method in model.supported_generation_methods]
            if 'generateContent' in supported_methods:
                print(f"✅ {model.name}")
                print(f"   Display Name: {model.display_name}")
                print(f"   Description: {model.description}")
                print(f"   Supported Methods: {', '.join(supported_methods)}")
                print()
            else:
                print(f"⚠️  {model.name} (does not support generateContent)")
                print()
                
    except Exception as e:
        print(f"❌ Error listing models: {e}")
        print("Make sure your API key is valid and you have internet connection")
