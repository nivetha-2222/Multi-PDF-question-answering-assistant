import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    process_and_index_multiple_pdfs,
    answer_question,
    clear_collection,
    DEFAULT_GROQ_MODEL,
    EMBEDDING_MODEL_NAME,
)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Multi-PDF Chatbot | RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .doc-pill {
        background-color: #EEF2F6;
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #1E3A8A;
        display: inline-block;
        margin: 2px;
    }
    .source-box {
        background-color: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
        border-radius: 6px;
        font-size: 0.85rem;
    }
    .source-header {
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)


# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_docs_signature" not in st.session_state:
    st.session_state.indexed_docs_signature = None

if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {}


# Sidebar: Multi-Document Management & Configuration
with st.sidebar:
    st.title("⚙️ RAG Controller")
    st.caption("Multi-Document Vector Retrieval Engine")

    # API Key check
    api_key_set = bool(os.getenv("GROQ_API_KEY"))
    if api_key_set:
        st.success("✅ Groq API Key Connected", icon="🔑")
    else:
        st.error("❌ Groq API Key Missing! Check your .env file.", icon="⚠️")

    st.divider()

    st.subheader("📂 Upload Multiple PDFs")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload multiple PDF files to query and cross-reference simultaneously."
    )

    if uploaded_files:
        # Create a unique signature based on filenames and sizes to detect changes
        current_signature = "-".join(sorted([f"{f.name}_{f.size}" for f in uploaded_files]))

        if st.session_state.indexed_docs_signature != current_signature:
            with st.spinner(f"⏳ Extracting and indexing {len(uploaded_files)} PDF(s) into Qdrant..."):
                temp_paths = []
                file_inputs = []

                try:
                    for f in uploaded_files:
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                        tmp.write(f.read())
                        tmp.flush()
                        temp_paths.append(tmp.name)
                        file_inputs.append((tmp.name, f.name))

                    stats = process_and_index_multiple_pdfs(file_inputs)
                    st.session_state.indexed_docs_signature = current_signature
                    st.session_state.doc_stats = stats
                    st.session_state.messages = []  # Reset chat history on new document set
                    st.success(f"Indexed **{len(uploaded_files)} PDF(s)** successfully!")

                except Exception as e:
                    st.error(f"Error during indexing: {str(e)}")
                finally:
                    # Clean up temporary files
                    for p in temp_paths:
                        if os.path.exists(p):
                            try:
                                os.remove(p)
                            except Exception:
                                pass

    # Document Stats display
    if st.session_state.doc_stats:
        st.markdown("### 📊 Indexing Overview")
        stats = st.session_state.doc_stats
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Documents", stats.get("total_documents", 0))
        with c2:
            st.metric("Pages", stats.get("total_pages", 0))
        with c3:
            st.metric("Chunks", stats.get("total_chunks", 0))

        st.markdown("**Indexed Documents:**")
        for doc in stats.get("documents", []):
            st.markdown(
                f"- 📄 **`{doc['filename']}`** ({doc['pages']} pgs, {doc['chunks']} chunks)"
            )

        if st.button("🗑️ Clear All Indexed Documents", use_container_width=True):
            clear_collection()
            st.session_state.indexed_docs_signature = None
            st.session_state.doc_stats = {}
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.markdown("### 🛠️ Architecture Specs")
    st.markdown(f"- **Embedding:** `{EMBEDDING_MODEL_NAME.split('/')[-1]}`")
    st.markdown("- **Vector DB:** `Qdrant (Local In-Memory / Disk)`")
    st.markdown(f"- **LLM Engine:** `{DEFAULT_GROQ_MODEL}` (Temp: 0.0)")
    st.markdown("- **Retrieval Top-K:** `8 Chunks`")
    st.markdown("- **Policy:** `Strict Hallucination-Free`")


# Main Dashboard Area
st.markdown('<div class="main-header">📚 Multi-PDF Chatbot (RAG Assistant)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Query, cross-reference, and compare across multiple PDF documents with strict page & file citations.</div>',
    unsafe_allow_html=True
)

if not st.session_state.doc_stats:
    st.info("👈 **Get Started:** Please upload one or more PDFs in the left sidebar to begin indexing and querying.")
    
    st.markdown("### 💡 What you can do with Multi-PDF Chat:")
    st.markdown("""
    - **Cross-Document Synthesis:** *"Compare the methodologies and conclusions between Document A and Document B."*
    - **Document-Specific & Page Queries:** *"What does Document 1 state on page 3 regarding data security?"*
    - **Global Content Summaries:** *"Provide a bulleted summary of key findings across all uploaded documents."*
    - **Zero-Hallucination Assurance:** The chatbot answers strictly from the uploaded PDFs; if information is missing, it will clearly state so.
    - **Precise Verification:** Every claim cites the exact `[filename.pdf, Page X]`.
    """)
    st.stop()

# Quick Prompt Suggestions
st.markdown("**Sample Prompt Ideas:**")
col_p1, col_p2, col_p3 = st.columns(3)
quick_prompt = None

with col_p1:
    if st.button("📊 Cross-document summary"):
        quick_prompt = "Summarize the key points, findings, and takeaways across all uploaded PDFs."
with col_p2:
    if st.button("🔍 Compare all documents"):
        quick_prompt = "Compare the topics, goals, and differences between the uploaded documents."
with col_p3:
    if st.button("❓ Key questions & answers"):
        quick_prompt = "Identify any numbered questions, core problems, or solutions mentioned in the documents."

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander(f"🔍 Retrieved {len(msg['sources'])} Grounding Source Chunks"):
                for s in msg["sources"]:
                    st.markdown(
                        f"""<div class="source-box">
                        <div class="source-header">📄 <b>{s['source']}</b> &nbsp;|&nbsp; 🔖 <b>Page {s['page']}</b> (Chunk {s['chunk_id']})</div>
                        {s['snippet']}
                        </div>""",
                        unsafe_allow_html=True
                    )

# Handle Chat Input
user_query = st.chat_input("Ask a question across your uploaded PDFs (e.g., 'What is covered on page 2?')...")

# If quick prompt button was clicked, use it
if quick_prompt:
    user_query = quick_prompt

if user_query:
    # 1. Display user query
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. Generate answer
    with st.chat_message("assistant"):
        with st.spinner("🔍 Retrieving cross-document context from Qdrant and generating grounded response..."):
            try:
                response_text, sources = answer_question(user_query)
                st.markdown(response_text)

                if sources:
                    with st.expander(f"🔍 Retrieved {len(sources)} Grounding Source Chunks"):
                        for s in sources:
                            st.markdown(
                                f"""<div class="source-box">
                                <div class="source-header">📄 <b>{s['source']}</b> &nbsp;|&nbsp; 🔖 <b>Page {s['page']}</b> (Chunk {s['chunk_id']})</div>
                                {s['snippet']}
                                </div>""",
                                unsafe_allow_html=True
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "sources": sources
                })

            except Exception as e:
                error_msg = f"⚠️ An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
