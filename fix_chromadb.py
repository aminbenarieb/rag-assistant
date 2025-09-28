#!/usr/bin/env python3
"""
ChromaDB troubleshooting and repair script.
Run this if you encounter ChromaDB collection errors.
"""

import os
import shutil
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def clear_chromadb(db_path: str = "./chroma_db"):
    """Clear the ChromaDB database completely."""
    if os.path.exists(db_path):
        print(f"🗑️  Clearing ChromaDB at {db_path}...")
        shutil.rmtree(db_path)
        print("✅ ChromaDB cleared successfully")
    else:
        print("📭 No ChromaDB found to clear")


def test_chromadb_setup():
    """Test ChromaDB setup and collection creation."""
    print("🧪 Testing ChromaDB setup...")
    
    try:
        import chromadb
        from embedder import Embedder
        
        # Test basic ChromaDB functionality
        client = chromadb.PersistentClient(path="./test_chroma")
        print("✅ ChromaDB client created")
        
        # Test collection creation
        collection = client.create_collection(
            name="test_collection",
            metadata={"hnsw:space": "cosine"}
        )
        print("✅ Test collection created")
        
        # Test embedder
        embedder = Embedder()
        test_embedding = embedder.embed_text("Test text")
        print(f"✅ Embedder working (dimension: {len(test_embedding)})")
        
        # Test adding documents
        collection.add(
            embeddings=[test_embedding.tolist()],
            documents=["Test document"],
            metadatas=[{"source": "test"}],
            ids=["test-1"]
        )
        print("✅ Document added to collection")
        
        # Test search
        results = collection.query(
            query_embeddings=[test_embedding.tolist()],
            n_results=1
        )
        print(f"✅ Search working (found {len(results['documents'][0])} results)")
        
        # Cleanup test database
        shutil.rmtree("./test_chroma", ignore_errors=True)
        print("✅ Test completed successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ ChromaDB test failed: {e}")
        # Cleanup test database on failure
        shutil.rmtree("./test_chroma", ignore_errors=True)
        return False


def repair_chromadb():
    """Attempt to repair ChromaDB issues."""
    print("🔧 Attempting to repair ChromaDB...")
    
    # Clear existing database
    clear_chromadb()
    
    # Test setup
    if test_chromadb_setup():
        print("✅ ChromaDB repair successful!")
        return True
    else:
        print("❌ ChromaDB repair failed")
        return False


def main():
    """Main repair function."""
    print("🛠️  ChromaDB Troubleshooting Tool")
    print("=" * 40)
    
    # Check if we have ChromaDB issues
    try:
        from config_manager import ConfigManager
        from rag_engine import RAGEngine
        
        config_manager = ConfigManager()
        config = config_manager.get_config()
        
        print("📋 Current configuration:")
        chroma_config = config.get("chroma", {})
        db_path = chroma_config.get("persist_directory", "./chroma_db")
        collection_name = chroma_config.get("collection_name", "rag_documents")
        
        print(f"  Database path: {db_path}")
        print(f"  Collection name: {collection_name}")
        print(f"  Database exists: {os.path.exists(db_path)}")
        
        # Try to initialize RAG engine
        print("\n🧪 Testing RAG Engine initialization...")
        try:
            rag_engine = RAGEngine(config)
            db_info = rag_engine.get_database_info()
            print(f"✅ RAG Engine initialized successfully")
            print(f"📊 Database info: {db_info}")
            
        except Exception as e:
            print(f"❌ RAG Engine initialization failed: {e}")
            print("\n🔧 Attempting repair...")
            
            if repair_chromadb():
                print("\n🎉 Repair successful! Try running your app again.")
            else:
                print("\n💡 Manual steps to fix:")
                print("1. Make sure you have installed all requirements:")
                print("   pip install -r requirements.txt")
                print("2. Clear the database manually:")
                print(f"   rm -rf {db_path}")
                print("3. Restart your application")
                
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure you have installed all requirements:")
        print("pip install -r requirements.txt")
    
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
