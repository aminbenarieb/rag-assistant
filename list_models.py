#!/usr/bin/env python3
"""
Utility script to list available Gemini models.
Use this to find the correct model names for your configuration.
"""

import os
import sys
from llm_client import list_gemini_models


def main():
    """Main function to list available models."""
    print("🔍 Gemini Model Discovery Tool")
    print("=" * 40)
    
    # Check if API key is available
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY environment variable not set")
        print("\nTo use this tool:")
        print("1. Get your API key from: https://makersuite.google.com/app/apikey")
        print("2. Set it as an environment variable:")
        print("   export GOOGLE_API_KEY='your-api-key-here'")
        print("3. Run this script again")
        sys.exit(1)
    
    print(f"✅ Using API key: {api_key[:10]}...")
    print()
    
    # List available models
    list_gemini_models(api_key)
    
    print("\n💡 Recommended Models for RAG:")
    print("- gemini-pro: Best balance of speed and quality")
    print("- gemini-pro-vision: If you need image understanding")
    
    print("\n🔧 To update your configuration:")
    print("1. Edit config.yaml")
    print("2. Update the 'model' field under 'gemini' section")
    print("3. Use one of the model names listed above")


if __name__ == "__main__":
    main()
