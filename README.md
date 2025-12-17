# RAG System with Groq LLM

A Retrieval-Augmented Generation (RAG) system built with LangChain, FAISS, and Groq's LLM API. Upload PDF documents and ask questions to get accurate, context-aware answers with source citations.

## Features

- **Multi-PDF Upload**: Upload and process multiple PDF documents simultaneously
- **Intelligent Q&A**: Ask questions and get answers based on your uploaded documents
- **Source Citations**: View the exact document chunks used to generate each answer
- **Automatic Summarization**: Get concise summaries of answers with adjustable length
- **Fast Inference**: Powered by Groq's lightning-fast LLM API
- **Vector Search**: Uses FAISS for efficient similarity search
- **Modern UI**: Clean and intuitive Streamlit interface

## Architecture

```
PDFs → Text Extraction → Chunking → Embeddings → FAISS Vector Store
                                                         ↓
User Query → Retrieval → Context + Query → Groq LLM → Answer
```

## Prerequisites

- Python 3.8 or higher
- Groq API Key ([Get it here](https://console.groq.com))

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ragWord
```

### 2. Create a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Project Structure

```
ragWord/
│
├── app.py                 # Streamlit web interface
├── rag.py                 # RAG system implementation
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create this)
├── uploads/              # Uploaded PDF files (auto-created)
└── README.md             # This file
```

## Usage

### 1. Start the application

```bash
streamlit run app.py
```

### 2. Upload Documents

- Click "Browse files" or drag and drop PDF documents
- Multiple files can be uploaded at once
- Wait for the system to process and build the knowledge base

### 3. Ask Questions

- Enter your question in the text input field
- Adjust the summary length using the slider (50-300 words)
- Click "Search" to get your answer

### 4. View Results

- **Answer**: The main response from the AI
- **Summary**: A concise version of the answer
- **Source Chunks**: Expandable sections showing the exact text used from your documents

## Configuration

### Adjust Chunk Size

In `rag.py`, modify the text splitter parameters:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # Increase for larger chunks
    chunk_overlap=50     # Increase for more context overlap
)
```

### Change Number of Retrieved Documents

In `rag.py`, modify the retriever:

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}  # Change 5 to retrieve more/fewer chunks
)
```

### Switch LLM Model

In `rag.py`, change the model name:

```python
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama3-8b-8192",  # Try: llama3-70b-8192, mixtral-8x7b-32768
    temperature=0.2
)
```

## 📚 Available Groq Models

- `llama3-8b-8192` - Fast, efficient (default)
- `llama3-70b-8192` - More accurate, slower
- `mixtral-8x7b-32768` - Larger context window
- `gemma-7b-it` - Google's Gemma model

## 🛠️ Troubleshooting

### Import Errors

If you encounter module import errors:

```bash
pip uninstall langchain langchain-community langchain-core -y
pip install -r requirements.txt --upgrade
```

### API Key Issues

Verify your `.env` file:
- Check the file is in the project root
- Ensure the key is correct: `GROQ_API_KEY=gsk_...`
- Restart the application after changing `.env`

### Memory Issues

For large documents:
- Reduce `chunk_size` in `rag.py`
- Process fewer documents at once
- Use a smaller embedding model

### Slow Performance

- Switch to a faster Groq model (e.g., `llama3-8b-8192`)
- Reduce the number of retrieved chunks (`k` parameter)
- Use smaller PDF files

## Security Notes

- **Never commit your `.env` file** to version control
- Keep your Groq API key secure
- Uploaded files are stored locally in the `uploads/` directory
- Clear the `uploads/` folder periodically to free up space

## Requirements

```txt
langchain>=0.1.0
langchain-community>=0.0.20
langchain-core>=0.1.0
langchain-text-splitters>=0.0.1
langchain-groq>=0.0.1
faiss-cpu
tiktoken
pypdf
streamlit
python-dotenv
sentence-transformers
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- [LangChain](https://www.langchain.com/) - Framework for LLM applications
- [Groq](https://groq.com/) - Ultra-fast LLM inference
- [FAISS](https://github.com/facebookresearch/faiss) - Vector similarity search
- [Streamlit](https://streamlit.io/) - Web app framework
- [Sentence Transformers](https://www.sbert.net/) - Embedding models

## Support

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Made by Sai Sudharsan**