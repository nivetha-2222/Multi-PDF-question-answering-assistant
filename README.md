# 📚 Multi-PDF Chatbot (RAG Assistant)

A Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **Qdrant**, **HuggingFace Embeddings**, and **Groq** that lets users upload multiple PDF documents and ask questions across all of them with strict page-level citations.

🔗 **Live Demo:** [https://multi-pdf-chatbot-rag-assistant.streamlit.app/](https://multi-pdf-chatbot-rag-assistant.streamlit.app/)

---

## ✨ Key Features

- **Multi-PDF Indexing:** Upload and index multiple PDF files simultaneously into Qdrant.
- **Cross-Document Synthesis:** Compare, summarize, and cross-reference facts across multiple documents in a single query.
- **Page-Aware Retrieval:** Detects page-specific queries (e.g., *"What is covered on page 2?"*) and applies Qdrant payload filtering on `metadata.page`.
- **Strict Zero-Hallucination Policy:** Answers strictly from the retrieved PDF context (`temperature=0.0`) and clearly states when information is not present in the uploaded documents.
- **Verifiable Citations & Grounding Snippets:** Every answer cites `[filename.pdf, Page X]`, with an expandable **Retrieved Grounding Source Chunks** view for verification.
- **Quick Prompt Suggestions & One-Click Reset:** Sample prompt buttons for instant exploration and a sidebar button to clear indexed documents.

---

## 🛠️ Tech Stack & Architecture

| Component | Technology |
| :--- | :--- |
| **Frontend UI** | Streamlit |
| **RAG Orchestration** | LangChain (`langchain`, `langchain-core`, `langchain-community`) |
| **LLM Inference** | Groq API (`qwen/qwen3.8-27b`, `temperature=0.0`, `max_tokens=700`) |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (CPU, 384-dim) |
| **Vector Database** | Qdrant (`qdrant-client`, `langchain-qdrant`, Cosine similarity, `top_k=8`) |
| **PDF Processing** | `pypdf` (`PyPDFLoader`) + `RecursiveCharacterTextSplitter` (`chunk_size=900`, `chunk_overlap=150`) |

---

## 📂 Project Structure

```text
├── app.py              # Streamlit UI, sidebar controls, file upload & chat interface
├── rag_pipeline.py     # PDF chunking, HuggingFace embeddings, Qdrant indexing & Groq RAG chain
├── requirements.txt    # Python dependencies
├── test_rag.py         # End-to-end test script generating sample PDFs and running test queries
├── .env.example        # Environment variable template (GROQ_API_KEY)
└── .gitignore          # Excludes venv, .env, local Qdrant storage, and cache files
```

---

## 🚀 Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/nivetha-2222/Multi-PDF-question-answering-assistant.git
cd Multi-PDF-question-answering-assistant
```

### 2. Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
1. Create a `.env` file in the project root (you can copy `.env.example`):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
2. Get a free API key from the [Groq Console](https://console.groq.com/keys).

### 5. Launch the App
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.

*(Optional)* Run the end-to-end pipeline test (requires `reportlab`):
```bash
python test_rag.py
```

---

## 📸 Screenshots

> *Tip: Take a screenshot of your live app in action, save it as `assets/demo.png`, and embed it here using `![Multi-PDF Chatbot Demo](assets/demo.png)`.*
