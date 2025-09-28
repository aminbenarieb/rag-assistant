"""
Streamlit application for the Hybrid RAG Assistant.
Provides a web interface for document processing and question answering.
"""

import streamlit as st
import logging
import os
from pathlib import Path
import tempfile
import shutil
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import our modules
from config_manager import ConfigManager
from rag_engine import RAGEngine
from llm_client import create_llm_client

# Page configuration
st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def initialize_rag_engine():
    """Initialize RAG engine with caching."""
    try:
        config_manager = ConfigManager()
        config = config_manager.get_config()
        rag_engine = RAGEngine(config)
        return rag_engine, config_manager
    except Exception as e:
        st.error(f"Failed to initialize RAG engine: {e}")
        return None, None


def display_header():
    """Display application header."""
    st.title("🤖 Hybrid RAG Assistant")
    st.markdown("""
    A minimal RAG assistant that can switch between **online** (Gemini Pro) and **offline** (Ollama) modes.
    Upload PDF documents and ask questions to get AI-powered answers based on your documents.
    """)


def display_sidebar(config_manager: ConfigManager):
    """Display sidebar with configuration options."""
    st.sidebar.header("⚙️ Configuration")
    
    # LLM Mode Selection
    current_mode = config_manager.get_llm_mode()
    mode_options = ["gemini", "ollama"]
    mode_labels = {
        "gemini": "🌐 Online (Gemini Pro)",
        "ollama": "💻 Offline (Ollama)"
    }
    
    selected_mode = st.sidebar.selectbox(
        "Select LLM Mode",
        mode_options,
        index=mode_options.index(current_mode),
        format_func=lambda x: mode_labels[x]
    )
    
    if selected_mode != current_mode:
        config_manager.set_llm_mode(selected_mode)
        st.rerun()
    
    # Configuration status
    st.sidebar.subheader("📊 Status")
    
    if selected_mode == "gemini":
        if config_manager.is_gemini_configured():
            st.sidebar.success("✅ Gemini configured")
        else:
            st.sidebar.error("❌ Gemini API key missing")
            st.sidebar.markdown("Set `GOOGLE_API_KEY` environment variable")
    
    elif selected_mode == "ollama":
        if config_manager.is_ollama_configured():
            st.sidebar.success("✅ Ollama configured")
            ollama_config = config_manager.get_section("ollama")
            st.sidebar.info(f"Model: {ollama_config.get('model', 'N/A')}")
        else:
            st.sidebar.error("❌ Ollama not configured")
    
    # Advanced settings
    with st.sidebar.expander("🔧 Advanced Settings"):
        retrieval_config = config_manager.get_section("retrieval")
        
        top_k = st.number_input(
            "Top-K Results",
            min_value=1,
            max_value=20,
            value=retrieval_config.get("top_k", 5),
            help="Number of document chunks to retrieve"
        )
        
        if top_k != retrieval_config.get("top_k", 5):
            config_manager.update_section("retrieval", {"top_k": top_k})


def display_document_upload(rag_engine: RAGEngine):
    """Display document upload interface."""
    st.header("📄 Document Processing")
    
    # Database info
    db_info = rag_engine.get_database_info()
    if db_info["exists"] and db_info["count"] > 0:
        st.info(f"📚 Database contains {db_info['count']} document chunks")
    else:
        st.warning("📭 No documents in database. Upload PDFs to get started!")
    
    # File upload
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files to add to the knowledge base"
    )
    
    if uploaded_files:
        if st.button("🔄 Process Documents", type="primary"):
            process_documents(uploaded_files, rag_engine)


def process_documents(uploaded_files, rag_engine: RAGEngine):
    """Process uploaded PDF files."""
    with st.spinner("Processing documents..."):
        # Create temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save uploaded files
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            
            # Process documents
            try:
                num_docs = rag_engine.process_documents(temp_dir)
                st.success(f"✅ Successfully processed {num_docs} document chunks!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error processing documents: {e}")


def display_chat_interface(rag_engine: RAGEngine, config_manager: ConfigManager):
    """Display chat interface."""
    st.header("💬 Ask Questions")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📖 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**{i}. {source['source']}**")
                        st.markdown(f"_{source['text'][:200]}..._")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, sources = generate_response(prompt, rag_engine, config_manager)
                st.markdown(response)
                
                if sources:
                    with st.expander("📖 Sources"):
                        for i, source in enumerate(sources, 1):
                            st.markdown(f"**{i}. {source['metadata']['source']}**")
                            st.markdown(f"_{source['text'][:200]}..._")
        
        # Add assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "sources": [{"source": s["metadata"]["source"], "text": s["text"]} for s in sources]
        })


def generate_response(query: str, rag_engine: RAGEngine, config_manager: ConfigManager):
    """Generate response using RAG."""
    try:
        # Search for relevant documents
        search_results = rag_engine.search_documents(query)
        
        if not search_results:
            return "I couldn't find any relevant information in the uploaded documents. Please make sure you have uploaded and processed PDF files.", []
        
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
        return f"Sorry, I encountered an error: {str(e)}", []


def display_footer():
    """Display footer information."""
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🚀 Built for GDG Demo | 
        <a href="https://github.com" target="_blank">GitHub</a> | 
        Switch between online and offline AI modes seamlessly!</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    """Main application function."""
    # Initialize components
    rag_engine, config_manager = initialize_rag_engine()
    
    if not rag_engine or not config_manager:
        st.error("Failed to initialize application. Please check your configuration.")
        return
    
    # Display UI components
    display_header()
    display_sidebar(config_manager)
    
    # Create two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        display_document_upload(rag_engine)
    
    with col2:
        display_chat_interface(rag_engine, config_manager)
    
    display_footer()


if __name__ == "__main__":
    main()
