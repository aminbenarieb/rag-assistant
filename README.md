# 🤖 Hybrid RAG Assistant

A minimal RAG (Retrieval-Augmented Generation) assistant that seamlessly switches between **online** (Google Gemini) and **offline** (Ollama) AI models. Perfect for demonstrations, privacy-conscious applications, or environments with varying internet connectivity.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## ✨ Key Features

- **🔄 Hybrid AI**: Switch between Google Gemini Pro (cloud) and local models (Ollama)
- **📄 PDF Processing**: Upload and process multiple PDF documents
- **🔍 Semantic Search**: ChromaDB vector database with intelligent retrieval
- **💬 Chat Interface**: Modern Streamlit UI with real-time responses
- **🛠️ CLI Support**: Command-line interface for automation
- **⚙️ Easy Configuration**: YAML config with environment variable support

## 🚀 Quick Start

### 1. Installation
```bash
git clone https://github.com/yourusername/rag-assistant.git
cd rag-assistant
pip install -r requirements.txt
```

### 2. Setup API Key
```bash
# Get your key from: https://makersuite.google.com/app/apikey
export GOOGLE_API_KEY="your-google-api-key"
```

### 3. Run the App
```bash
streamlit run app.py
```

## 🎯 Usage

1. **Upload PDFs**: Drag and drop PDF files in the web interface
2. **Switch Modes**: Toggle between online (Gemini) and offline (Ollama) in the sidebar
3. **Ask Questions**: Chat with your documents using natural language
4. **View Sources**: See which document sections were used for each answer

## 🏗️ Architecture

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ Streamlit   │    │ RAG Engine  │    │ LLM Client  │
│ Interface   │────│             │────│             │
│             │    │ • PDF Parse │    │ • Gemini    │
│ • Chat      │    │ • Chunking  │    │ • Ollama    │
│ • Upload    │    │ • Embedding │    │             │
└─────────────┘    └─────────────┘    └─────────────┘
                          │
                   ┌─────────────┐
                   │  ChromaDB   │
                   │ Vector Store│
                   └─────────────┘
```

## 🛠️ Advanced Setup

### Offline Mode (Optional)
For local AI models, install Ollama:
```bash
# macOS
brew install ollama

# Start server
ollama serve

# Pull a model
ollama pull mistral:7b
```

### CLI Usage
```bash
# Process documents and start interactive chat
python cli.py --pdf-folder ./documents --interactive

# Single question
python cli.py --query "What are the main topics?"

# Use offline mode
python cli.py --mode ollama --interactive
```

## 📁 Project Structure

```
rag-assistant/
├── app.py              # Streamlit web interface
├── cli.py              # Command-line interface
├── rag_engine.py       # Core RAG logic
├── llm_client.py       # AI model clients
├── embedder.py         # Text embedding
├── config_manager.py   # Configuration management
├── config.yaml         # Settings
└── requirements.txt    # Dependencies
```

## 🔧 Configuration

Edit `config.yaml` or use environment variables:

```yaml
llm_mode: "gemini"  # or "ollama"

gemini:
  model: "gemini-pro"
  
ollama:
  base_url: "http://localhost:11434"
  model: "mistral:7b"

embeddings:
  model: "all-MiniLM-L6-v2"
  chunk_size: 1000
```

## 🚨 Troubleshooting

**Google API Issues:**
```bash
# List available models
python list_models.py

# Test setup
python test_setup.py
```

**Database Issues:**
```bash
# Clear and reset database
python fix_chromadb.py
```

**Ollama Connection:**
```bash
# Make sure Ollama is running
ollama serve
```

## 🎪 Demo Use Cases

- **Education**: Compare online vs offline AI capabilities
- **Privacy**: Demonstrate local AI for sensitive documents  
- **Hybrid Workflows**: Show seamless switching between modes
- **Development**: Prototype RAG applications quickly

## 📊 Model Comparison

| Feature | Google Gemini | Local (Ollama) |
|---------|---------------|----------------|
| Quality | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Speed | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Privacy | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| Cost | API costs | Free |
| Offline | ❌ | ✅ |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Streamlit](https://streamlit.io/) for the web framework
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [SentenceTransformers](https://www.sbert.net/) for embeddings
- [Ollama](https://ollama.ai/) for local model serving
- [Google AI](https://ai.google.dev/) for Gemini API

---

**Built for the AI community** 🚀 Perfect for GDG talks, hackathons, and educational demos!