#!/usr/bin/env python3
"""
Test script to validate the RAG Assistant setup.
Run this after installing requirements to check if everything is working.
"""

import sys
import importlib
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported."""
    print("🔍 Testing package imports...")
    
    required_packages = [
        ('streamlit', 'Streamlit web framework'),
        ('sentence_transformers', 'SentenceTransformers for embeddings'),
        ('chromadb', 'ChromaDB vector database'),
        ('PyPDF2', 'PDF processing'),
        ('yaml', 'YAML configuration'),
        ('requests', 'HTTP requests'),
        ('numpy', 'Numerical computing'),
    ]
    
    optional_packages = [
        ('google.generativeai', 'Google Generative AI (Gemini)'),
    ]
    
    success = True
    
    # Test required packages
    for package, description in required_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}: {description}")
        except ImportError:
            print(f"  ❌ {package}: {description} - NOT FOUND")
            success = False
    
    # Test optional packages
    print("\n🔧 Testing optional packages...")
    for package, description in optional_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}: {description}")
        except ImportError:
            print(f"  ⚠️  {package}: {description} - Optional, install if needed")
    
    return success


def test_modules():
    """Test if our custom modules can be imported."""
    print("\n📦 Testing custom modules...")
    
    modules = [
        'config_manager',
        'embedder',
        'llm_client',
        'rag_engine',
    ]
    
    success = True
    
    for module in modules:
        try:
            importlib.import_module(module)
            print(f"  ✅ {module}")
        except ImportError as e:
            print(f"  ❌ {module}: {e}")
            success = False
    
    return success


def test_config():
    """Test configuration loading."""
    print("\n⚙️ Testing configuration...")
    
    try:
        from config_manager import ConfigManager
        config_manager = ConfigManager()
        config = config_manager.get_config()
        
        print(f"  ✅ Configuration loaded")
        print(f"  📋 LLM Mode: {config_manager.get_llm_mode()}")
        print(f"  🌐 Gemini configured: {config_manager.is_gemini_configured()}")
        print(f"  💻 Ollama configured: {config_manager.is_ollama_configured()}")
        
        return True
    except Exception as e:
        print(f"  ❌ Configuration error: {e}")
        return False


def test_embedder():
    """Test embedder functionality."""
    print("\n🔤 Testing embedder...")
    
    try:
        from embedder import Embedder
        embedder = Embedder()
        
        # Test embedding generation
        test_text = "This is a test sentence for embedding."
        embedding = embedder.embed_text(test_text)
        
        print(f"  ✅ Embedder initialized")
        print(f"  📏 Embedding dimension: {embedder.get_embedding_dimension()}")
        print(f"  🧮 Test embedding shape: {embedding.shape}")
        
        return True
    except Exception as e:
        print(f"  ❌ Embedder error: {e}")
        return False


def test_vector_store():
    """Test vector store functionality."""
    print("\n🗄️ Testing vector store...")
    
    try:
        from rag_engine import VectorStore
        from embedder import Embedder
        
        # Create temporary vector store
        vector_store = VectorStore(persist_directory="./test_chroma", collection_name="test")
        embedder = Embedder()
        
        vector_store.create_collection(embedder)
        
        print(f"  ✅ Vector store initialized")
        print(f"  📊 Collection info: {vector_store.get_collection_info()}")
        
        # Cleanup
        import shutil
        shutil.rmtree("./test_chroma", ignore_errors=True)
        
        return True
    except Exception as e:
        print(f"  ❌ Vector store error: {e}")
        return False


def main():
    """Run all tests."""
    print("🧪 RAG Assistant Setup Test")
    print("=" * 40)
    
    tests = [
        ("Package Imports", test_imports),
        ("Custom Modules", test_modules),
        ("Configuration", test_config),
        ("Embedder", test_embedder),
        ("Vector Store", test_vector_store),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
        
        print()  # Add spacing between tests
    
    # Summary
    print("📊 Test Summary")
    print("-" * 20)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} {test_name}")
        if result:
            passed += 1
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your RAG Assistant is ready to use.")
        print("\nNext steps:")
        print("  1. Set your API keys (see env.example)")
        print("  2. Run: streamlit run app.py")
        print("  3. Or try: python cli.py --help")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please check the errors above.")
        print("Make sure you've installed all requirements:")
        print("  pip install -r requirements.txt")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
