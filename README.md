# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit and LangChain that answers questions based on PDF documents.

## Features

- **PDF Document Processing**: Loads and processes PDF files for question answering
- **Vector Search**: Uses FAISS for efficient similarity search
- **HuggingFace Embeddings**: Leverages `all-MiniLM-L12-v2` for document embeddings
- **Groq LLM**: Powered by Llama 3.1 8B for fast inference
- **Chat Interface**: Interactive Streamlit UI with conversation history

## Architecture

The chatbot uses a RAG pipeline:
1. PDF documents are loaded and split into chunks
2. Chunks are embedded using HuggingFace embeddings
3. Embeddings are stored in a FAISS vector store
4. User queries retrieve relevant chunks via similarity search
5. Retrieved context is passed to the LLM for answer generation

## Prerequisites

- Python 3.14+
- Groq API key

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd rag-chatbot
   ```

2. Install dependencies:
   ```bash
   pip install -e .
   ```

3. Create a `.env` file with your Groq API key:
   ```
   GROQ_API_KEY=your_api_key_here
   ```

4. Add your PDF file (default: `aws-overview.pdf`) to the project root.

## Usage

Run the Streamlit app:
```bash
streamlit run main.py
```

## Dependencies

- `streamlit` - Web UI framework
- `langchain` - LLM orchestration
- `langchain-groq` - Groq LLM integration
- `langchain-community` - Document loaders and vector stores
- `faiss-cpu` - Vector similarity search
- `sentence-transformers` - HuggingFace embeddings
- `pypdf` - PDF parsing
- `python-dotenv` - Environment variable management

## License

MIT
