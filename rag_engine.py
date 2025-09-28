"""
RAG Engine module for document processing, embedding, and retrieval.
Handles PDF processing, text chunking, and vector database operations.
"""

import logging
import os
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path
import uuid

try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logging.warning("PyPDF2 not available. Install with: pip install PyPDF2")

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logging.warning("ChromaDB not available. Install with: pip install chromadb")

from embedder import Embedder

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles PDF document processing and text extraction."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        if not PDF_AVAILABLE:
            raise ImportError("PyPDF2 package not available")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(f"Initialized DocumentProcessor with chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text content
        """
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {e}")
            return ""
    
    def process_pdf_folder(self, folder_path: str) -> List[Dict[str, Any]]:
        """
        Process all PDF files in a folder.
        
        Args:
            folder_path: Path to folder containing PDF files
            
        Returns:
            List of documents with metadata
        """
        folder_path = Path(folder_path)
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        documents = []
        pdf_files = list(folder_path.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in {folder_path}")
            return documents
        
        logger.info(f"Processing {len(pdf_files)} PDF files")
        
        for pdf_file in pdf_files:
            try:
                text = self.extract_text_from_pdf(str(pdf_file))
                if text:
                    chunks = self.chunk_text(text)
                    for i, chunk in enumerate(chunks):
                        documents.append({
                            "id": str(uuid.uuid4()),
                            "text": chunk,
                            "source": pdf_file.name,
                            "chunk_index": i,
                            "metadata": {
                                "file_path": str(pdf_file),
                                "chunk_size": len(chunk),
                                "total_chunks": len(chunks)
                            }
                        })
                    logger.info(f"Processed {pdf_file.name}: {len(chunks)} chunks")
                else:
                    logger.warning(f"No text extracted from {pdf_file.name}")
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {e}")
        
        logger.info(f"Total documents processed: {len(documents)}")
        return documents
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at a sentence or word boundary
            if end < len(text):
                # Look for sentence boundary (. ! ?)
                for i in range(end, max(start + self.chunk_size // 2, end - 100), -1):
                    if text[i] in '.!?':
                        end = i + 1
                        break
                else:
                    # Look for word boundary
                    for i in range(end, max(start + self.chunk_size // 2, end - 50), -1):
                        if text[i].isspace():
                            end = i
                            break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.chunk_overlap
        
        return chunks


class VectorStore:
    """Handles vector database operations using ChromaDB."""
    
    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "rag_documents"):
        """
        Initialize vector store.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
        """
        if not CHROMA_AVAILABLE:
            raise ImportError("ChromaDB package not available")
        
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Create persist directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = None
        
        logger.info(f"Initialized VectorStore at {persist_directory}")
    
    def create_collection(self, embedder: Embedder) -> None:
        """
        Create or get collection.
        
        Args:
            embedder: Embedder instance for generating embeddings
        """
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
        except Exception:
            # Collection doesn't exist, create it
            try:
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
            except Exception as e:
                logger.error(f"Failed to create collection: {e}")
                raise
    
    def add_documents(self, documents: List[Dict[str, Any]], embedder: Embedder) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of document dictionaries
            embedder: Embedder instance for generating embeddings
        """
        if not self.collection:
            self.create_collection(embedder)
        
        if not documents:
            logger.warning("No documents to add")
            return
        
        # Extract texts and generate embeddings
        texts = [doc["text"] for doc in documents]
        embeddings = embedder.embed_texts(texts)
        
        # Prepare data for ChromaDB
        ids = [doc["id"] for doc in documents]
        metadatas = []
        
        for doc in documents:
            metadata = {
                "source": doc["source"],
                "chunk_index": doc["chunk_index"],
                "text_length": len(doc["text"])
            }
            metadata.update(doc.get("metadata", {}))
            metadatas.append(metadata)
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} documents to vector store")
    
    def search(self, query: str, embedder: Embedder, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            embedder: Embedder instance for query embedding
            top_k: Number of top results to return
            
        Returns:
            List of search results
        """
        if not self.collection:
            try:
                self.create_collection(embedder)
            except Exception:
                logger.warning("Collection not initialized and cannot be created")
                return []
        
        # Check if collection is empty
        if self.collection.count() == 0:
            logger.warning("Collection is empty")
            return []
        
        # Generate query embedding
        query_embedding = embedder.embed_text(query)
        
        # Search in collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        # Format results
        search_results = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                search_results.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i] if "distances" in results else None
                })
        
        logger.info(f"Found {len(search_results)} results for query")
        return search_results
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        if not self.collection:
            return {"count": 0, "exists": False}
        
        count = self.collection.count()
        return {
            "count": count,
            "exists": True,
            "name": self.collection_name
        }


class RAGEngine:
    """Main RAG engine that orchestrates document processing and retrieval."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize RAG engine.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Initialize components
        embedding_config = config.get("embeddings", {})
        self.embedder = Embedder(embedding_config.get("model", "all-MiniLM-L6-v2"))
        
        self.processor = DocumentProcessor(
            chunk_size=embedding_config.get("chunk_size", 1000),
            chunk_overlap=embedding_config.get("chunk_overlap", 200)
        )
        
        chroma_config = config.get("chroma", {})
        self.vector_store = VectorStore(
            persist_directory=chroma_config.get("persist_directory", "./chroma_db"),
            collection_name=chroma_config.get("collection_name", "rag_documents")
        )
        
        # Initialize collection
        self.vector_store.create_collection(self.embedder)
        
        logger.info("RAG Engine initialized successfully")
    
    def process_documents(self, pdf_folder: str) -> int:
        """
        Process PDF documents and add to vector store.
        
        Args:
            pdf_folder: Path to folder containing PDF files
            
        Returns:
            Number of documents processed
        """
        logger.info(f"Processing documents from: {pdf_folder}")
        
        # Process PDFs
        documents = self.processor.process_pdf_folder(pdf_folder)
        
        if not documents:
            logger.warning("No documents to process")
            return 0
        
        # Add to vector store
        self.vector_store.add_documents(documents, self.embedder)
        
        return len(documents)
    
    def search_documents(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of top results (uses config default if None)
            
        Returns:
            List of relevant documents
        """
        if top_k is None:
            top_k = self.config.get("retrieval", {}).get("top_k", 5)
        
        return self.vector_store.search(query, self.embedder, top_k)
    
    def get_database_info(self) -> Dict[str, Any]:
        """Get information about the vector database."""
        return self.vector_store.get_collection_info()
    
    def format_context(self, search_results: List[Dict[str, Any]]) -> str:
        """
        Format search results into context string.
        
        Args:
            search_results: List of search results
            
        Returns:
            Formatted context string
        """
        if not search_results:
            return ""
        
        context_parts = []
        for i, result in enumerate(search_results, 1):
            source = result.get("metadata", {}).get("source", "Unknown")
            text = result["text"]
            context_parts.append(f"[Document {i} - {source}]\n{text}")
        
        return "\n\n".join(context_parts)
