#!/usr/bin/env python3
"""
Command-line interface for the Hybrid RAG Assistant.
Alternative to the Streamlit web interface.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from config_manager import ConfigManager
from rag_engine import RAGEngine
from llm_client import create_llm_client

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def setup_argparser():
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Hybrid RAG Assistant - CLI Mode",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process PDFs and start interactive mode
  python cli.py --pdf-folder ./documents --interactive
  
  # Process PDFs and ask a single question
  python cli.py --pdf-folder ./documents --query "What is the main topic?"
  
  # Use offline mode with Ollama
  python cli.py --mode ollama --interactive
  
  # Get database info
  python cli.py --info
        """
    )
    
    parser.add_argument(
        '--pdf-folder',
        type=str,
        help='Path to folder containing PDF files to process'
    )
    
    parser.add_argument(
        '--query',
        type=str,
        help='Single query to ask (non-interactive mode)'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Start interactive chat mode'
    )
    
    parser.add_argument(
        '--mode',
        choices=['gemini', 'ollama'],
        help='LLM mode to use (overrides config file)'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of document chunks to retrieve (default: 5)'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show database information and exit'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser


def process_pdfs(pdf_folder: str, rag_engine: RAGEngine):
    """Process PDF files in the specified folder."""
    if not os.path.exists(pdf_folder):
        logger.error(f"PDF folder not found: {pdf_folder}")
        return False
    
    logger.info(f"Processing PDFs from: {pdf_folder}")
    
    try:
        num_docs = rag_engine.process_documents(pdf_folder)
        if num_docs > 0:
            logger.info(f"Successfully processed {num_docs} document chunks")
            return True
        else:
            logger.warning("No documents were processed")
            return False
    except Exception as e:
        logger.error(f"Error processing PDFs: {e}")
        return False


def ask_question(query: str, rag_engine: RAGEngine, config_manager: ConfigManager, top_k: int):
    """Ask a single question and return the answer."""
    try:
        # Search for relevant documents
        search_results = rag_engine.search_documents(query, top_k)
        
        if not search_results:
            return "I couldn't find any relevant information in the uploaded documents."
        
        # Format context
        context = rag_engine.format_context(search_results)
        
        # Create LLM client
        config = config_manager.get_config()
        llm_client = create_llm_client(config_manager.get_llm_mode(), config)
        
        # Generate response
        response = llm_client.generate_response(query, context)
        
        return response, search_results
        
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return f"Error: {str(e)}", []


def interactive_mode(rag_engine: RAGEngine, config_manager: ConfigManager, top_k: int):
    """Start interactive chat mode."""
    print("\n🤖 Hybrid RAG Assistant - Interactive Mode")
    print("=" * 50)
    print(f"LLM Mode: {config_manager.get_llm_mode()}")
    
    # Check database status
    db_info = rag_engine.get_database_info()
    if db_info["exists"] and db_info["count"] > 0:
        print(f"Database: {db_info['count']} document chunks loaded")
    else:
        print("Database: No documents loaded (use --pdf-folder to add documents)")
    
    print("\nType 'quit' or 'exit' to end the session.")
    print("Type 'help' for available commands.")
    print("-" * 50)
    
    while True:
        try:
            query = input("\n💬 You: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if query.lower() == 'help':
                print_help()
                continue
            
            if query.lower() == 'info':
                print_database_info(rag_engine)
                continue
            
            if query.lower().startswith('mode '):
                new_mode = query.split()[1]
                if new_mode in ['gemini', 'ollama']:
                    config_manager.set_llm_mode(new_mode)
                    print(f"✅ Switched to {new_mode} mode")
                else:
                    print("❌ Invalid mode. Use 'gemini' or 'ollama'")
                continue
            
            print("\n🤔 Thinking...")
            
            result = ask_question(query, rag_engine, config_manager, top_k)
            if isinstance(result, tuple):
                response, sources = result
                print(f"\n🤖 Assistant: {response}")
                
                if sources:
                    print(f"\n📖 Sources ({len(sources)} documents):")
                    for i, source in enumerate(sources, 1):
                        source_name = source["metadata"]["source"]
                        print(f"  {i}. {source_name}")
            else:
                print(f"\n🤖 Assistant: {result}")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def print_help():
    """Print help information."""
    print("""
Available commands:
  help          - Show this help message
  info          - Show database information
  mode <name>   - Switch LLM mode (gemini/ollama)
  quit/exit/q   - Exit the program
  
  Or just type your question naturally!
    """)


def print_database_info(rag_engine: RAGEngine):
    """Print database information."""
    db_info = rag_engine.get_database_info()
    print(f"""
📊 Database Information:
  Status: {'✅ Active' if db_info['exists'] else '❌ Empty'}
  Documents: {db_info['count']} chunks
  Collection: {db_info.get('name', 'N/A')}
    """)


def main():
    """Main CLI function."""
    parser = setup_argparser()
    args = parser.parse_args()
    
    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize configuration
        config_manager = ConfigManager(args.config)
        
        # Override mode if specified
        if args.mode:
            config_manager.set_llm_mode(args.mode)
        
        # Initialize RAG engine
        config = config_manager.get_config()
        rag_engine = RAGEngine(config)
        
        # Show info and exit if requested
        if args.info:
            print_database_info(rag_engine)
            return
        
        # Process PDFs if specified
        if args.pdf_folder:
            success = process_pdfs(args.pdf_folder, rag_engine)
            if not success:
                sys.exit(1)
        
        # Handle different modes
        if args.query:
            # Single query mode
            result = ask_question(args.query, rag_engine, config_manager, args.top_k)
            if isinstance(result, tuple):
                response, sources = result
                print(f"\nQuery: {args.query}")
                print(f"Answer: {response}")
                if sources:
                    print(f"\nSources:")
                    for i, source in enumerate(sources, 1):
                        print(f"  {i}. {source['metadata']['source']}")
            else:
                print(f"\nQuery: {args.query}")
                print(f"Answer: {result}")
        
        elif args.interactive:
            # Interactive mode
            interactive_mode(rag_engine, config_manager, args.top_k)
        
        else:
            # Default: show help
            parser.print_help()
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        logger.error(f"Application error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
