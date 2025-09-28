#!/usr/bin/env python3
"""
Example script demonstrating the RAG Assistant functionality.
This script shows how to use the RAG components programmatically.
"""

import os
import tempfile
from pathlib import Path

from config_manager import ConfigManager
from rag_engine import RAGEngine
from llm_client import create_llm_client


def create_sample_pdf_content():
    """Create sample text content for demonstration."""
    return """
    # Sample Document: Introduction to Machine Learning
    
    Machine Learning (ML) is a subset of artificial intelligence that enables computers 
    to learn and improve from experience without being explicitly programmed. It focuses 
    on developing algorithms that can access data and use it to learn for themselves.
    
    ## Types of Machine Learning
    
    1. **Supervised Learning**: Uses labeled training data to learn a mapping function 
       from input variables to output variables.
    
    2. **Unsupervised Learning**: Finds hidden patterns in data without labeled examples.
    
    3. **Reinforcement Learning**: Learns through interaction with an environment using 
       rewards and penalties.
    
    ## Applications
    
    - Image recognition and computer vision
    - Natural language processing
    - Recommendation systems
    - Autonomous vehicles
    - Medical diagnosis
    
    ## Key Concepts
    
    - **Training Data**: The dataset used to train the model
    - **Features**: Individual measurable properties of observed phenomena
    - **Model**: The mathematical representation of a real-world process
    - **Overfitting**: When a model learns the training data too well
    - **Cross-validation**: Technique to assess model performance
    
    Machine learning has revolutionized many industries and continues to drive 
    innovation in technology and business applications.
    """


def example_basic_usage():
    """Demonstrate basic RAG functionality."""
    print("🚀 RAG Assistant Example - Basic Usage")
    print("=" * 50)
    
    # Initialize components
    config_manager = ConfigManager()
    config = config_manager.get_config()
    rag_engine = RAGEngine(config)
    
    # Create a temporary PDF-like document (in practice, you'd have real PDFs)
    print("📄 Creating sample document...")
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(create_sample_pdf_content())
        temp_file = f.name
    
    try:
        # Simulate document processing (normally done with PDFs)
        print("🔄 Processing document...")
        documents = [{
            "id": "sample-doc-1",
            "text": create_sample_pdf_content(),
            "source": "sample_ml_intro.pdf",
            "chunk_index": 0,
            "metadata": {
                "file_path": temp_file,
                "chunk_size": len(create_sample_pdf_content()),
                "total_chunks": 1
            }
        }]
        
        # Add to vector store
        rag_engine.vector_store.add_documents(documents, rag_engine.embedder)
        print(f"✅ Added {len(documents)} document to vector store")
        
        # Test queries
        test_queries = [
            "What is machine learning?",
            "What are the types of machine learning?",
            "What are some applications of ML?",
            "What is overfitting?"
        ]
        
        print(f"\n💬 Testing queries with {config_manager.get_llm_mode()} mode:")
        print("-" * 30)
        
        for query in test_queries:
            print(f"\n❓ Query: {query}")
            
            # Search for relevant documents
            search_results = rag_engine.search_documents(query, top_k=2)
            
            if search_results:
                print(f"📖 Found {len(search_results)} relevant chunks")
                
                # Format context
                context = rag_engine.format_context(search_results)
                
                # Create LLM client and generate response
                try:
                    llm_client = create_llm_client(config_manager.get_llm_mode(), config)
                    response = llm_client.generate_response(query, context)
                    print(f"🤖 Answer: {response[:200]}...")
                except Exception as e:
                    print(f"❌ Error generating response: {e}")
            else:
                print("📭 No relevant documents found")
    
    finally:
        # Cleanup
        if os.path.exists(temp_file):
            os.unlink(temp_file)


def example_mode_switching():
    """Demonstrate switching between LLM modes."""
    print("\n🔄 RAG Assistant Example - Mode Switching")
    print("=" * 50)
    
    config_manager = ConfigManager()
    
    print("Current configuration:")
    print(f"  LLM Mode: {config_manager.get_llm_mode()}")
    print(f"  Gemini configured: {config_manager.is_gemini_configured()}")
    print(f"  Ollama configured: {config_manager.is_ollama_configured()}")
    
    # Test mode switching
    original_mode = config_manager.get_llm_mode()
    
    for mode in ["gemini", "ollama"]:
        print(f"\n🔧 Testing {mode} mode...")
        config_manager.set_llm_mode(mode)
        
        try:
            config = config_manager.get_config()
            llm_client = create_llm_client(mode, config)
            print(f"✅ {mode.title()} client created successfully")
        except Exception as e:
            print(f"❌ Failed to create {mode} client: {e}")
    
    # Restore original mode
    config_manager.set_llm_mode(original_mode)


def example_configuration():
    """Demonstrate configuration management."""
    print("\n⚙️ RAG Assistant Example - Configuration")
    print("=" * 50)
    
    config_manager = ConfigManager()
    config = config_manager.get_config()
    
    print("Current configuration sections:")
    for section, values in config.items():
        print(f"  {section}: {type(values).__name__}")
        if isinstance(values, dict):
            for key, value in values.items():
                # Hide sensitive information
                if 'key' in key.lower() and value:
                    value = "***hidden***"
                print(f"    {key}: {value}")
        else:
            print(f"    value: {values}")


def main():
    """Run all examples."""
    print("🤖 Hybrid RAG Assistant - Examples")
    print("=" * 60)
    
    try:
        # Check basic setup
        print("🔍 Checking setup...")
        
        # Configuration example
        example_configuration()
        
        # Mode switching example
        example_mode_switching()
        
        # Basic usage example (only if we have a working LLM)
        config_manager = ConfigManager()
        if config_manager.is_gemini_configured() or config_manager.is_ollama_configured():
            example_basic_usage()
        else:
            print("\n⚠️ No LLM configured. Skipping basic usage example.")
            print("   Set GOOGLE_API_KEY for Gemini or install Ollama for offline mode.")
        
        print("\n✅ Examples completed successfully!")
        print("\nNext steps:")
        print("1. Set up your API keys or Ollama")
        print("2. Run the Streamlit app: streamlit run app.py")
        print("3. Or use the CLI: python cli.py --help")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("Please check your setup and configuration.")


if __name__ == "__main__":
    main()
