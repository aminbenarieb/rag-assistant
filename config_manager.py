"""
Configuration management module for the RAG assistant.
Handles loading and validation of configuration settings.
"""

import logging
import os
from typing import Dict, Any, Optional
import yaml

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        self._validate_config()
        self._override_with_env_vars()
        
        logger.info(f"Configuration loaded from {config_path}")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
                return config or {}
        except FileNotFoundError:
            logger.warning(f"Configuration file {self.config_path} not found. Using defaults.")
            return self._get_default_config()
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "llm_mode": "gemini",
            "gemini": {
                "api_key": "",
                "model": "gemini-1.5-pro"
            },
            "ollama": {
                "base_url": "http://localhost:11434",
                "model": "mistral:7b"
            },
            "embeddings": {
                "model": "all-MiniLM-L6-v2",
                "chunk_size": 1000,
                "chunk_overlap": 200
            },
            "chroma": {
                "persist_directory": "./chroma_db",
                "collection_name": "rag_documents"
            },
            "retrieval": {
                "top_k": 5,
                "similarity_threshold": 0.7
            }
        }
    
    def _validate_config(self) -> None:
        """Validate configuration settings."""
        required_sections = ["llm_mode", "embeddings", "chroma", "retrieval"]
        
        for section in required_sections:
            if section not in self.config:
                logger.warning(f"Missing configuration section: {section}")
        
        # Validate LLM mode
        valid_modes = ["gemini", "ollama"]
        if self.config.get("llm_mode") not in valid_modes:
            logger.warning(f"Invalid llm_mode. Must be one of: {valid_modes}")
            self.config["llm_mode"] = "gemini"
    
    def _override_with_env_vars(self) -> None:
        """Override configuration with environment variables."""
        # Google API key
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if google_api_key:
            if "gemini" not in self.config:
                self.config["gemini"] = {}
            self.config["gemini"]["api_key"] = google_api_key
            logger.info("Google API key loaded from environment variable")
        
        # LLM mode from environment
        llm_mode = os.getenv("LLM_MODE")
        if llm_mode:
            self.config["llm_mode"] = llm_mode
            logger.info(f"LLM mode set to {llm_mode} from environment variable")
    
    def get_config(self) -> Dict[str, Any]:
        """Get the complete configuration."""
        return self.config.copy()
    
    def get_llm_mode(self) -> str:
        """Get the current LLM mode."""
        return self.config.get("llm_mode", "gemini")
    
    def set_llm_mode(self, mode: str) -> None:
        """
        Set the LLM mode.
        
        Args:
            mode: LLM mode ("gemini" or "ollama")
        """
        valid_modes = ["gemini", "ollama"]
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode. Must be one of: {valid_modes}")
        
        self.config["llm_mode"] = mode
        logger.info(f"LLM mode set to: {mode}")
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get a specific configuration section.
        
        Args:
            section: Section name
            
        Returns:
            Section configuration
        """
        return self.config.get(section, {})
    
    def update_section(self, section: str, updates: Dict[str, Any]) -> None:
        """
        Update a configuration section.
        
        Args:
            section: Section name
            updates: Updates to apply
        """
        if section not in self.config:
            self.config[section] = {}
        
        self.config[section].update(updates)
        logger.info(f"Updated configuration section: {section}")
    
    def save_config(self, path: Optional[str] = None) -> None:
        """
        Save configuration to file.
        
        Args:
            path: Path to save to (uses original path if None)
        """
        save_path = path or self.config_path
        
        try:
            with open(save_path, 'w') as file:
                yaml.dump(self.config, file, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {save_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def is_gemini_configured(self) -> bool:
        """Check if Gemini is properly configured."""
        gemini_config = self.config.get("gemini", {})
        api_key = gemini_config.get("api_key") or os.getenv("GOOGLE_API_KEY")
        return bool(api_key)
    
    def is_ollama_configured(self) -> bool:
        """Check if Ollama is configured (basic check)."""
        ollama_config = self.config.get("ollama", {})
        return bool(ollama_config.get("base_url") and ollama_config.get("model"))
