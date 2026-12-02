import os
import re
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()

# Configuration Constants
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QDRANT_STORAGE_PATH = "./qdrant_storage"
DEFAULT_COLLECTION_NAME = "pdf_collection"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_MAX_OUTPUT_TOKENS = 700

# Global Singletons
_embedding_instance = None
_qdrant_client = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Initializes and caches the local HuggingFace embedding model (runs on CPU)."""
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_instance


def get_qdrant_client(storage_path: str = QDRANT_STORAGE_PATH) -> QdrantClient:
    """Initializes and caches Qdrant client. Supports local disk path or ':memory:'."""
    global _qdrant_client
    if storage_path == ":memory:":
        return QdrantClient(":memory:")
    if _qdrant_client is None:
        os.makedirs(storage_path, exist_ok=True)
        _qdrant_client = QdrantClient(path=storage_path)
    return _qdrant_client


def get_llm(
    model_name: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> ChatGroq:
    """
    Returns an authenticated Groq Chat model.
    Temperature is set to 0.0 for deterministic, hallucination-free generation.
    max_tokens is capped at 700 to stay within Groq's 1,000 OTPM free-tier limit.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Please add it to your .env file.")
    return ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )


def extract_page_number_from_query(query: str) -> int | None:
    """
    Detects if the user query is asking for a specific page (e.g. 'page 9', 'Page 12').
    Returns 1-based page number if found, otherwise None.
    """
    match = re.search(r"\bpage\s*(\d+)\b", query, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def clear_collection(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    storage_path: str = QDRANT_STORAGE_PATH
) -> None:
    """
    Safely wipes all points from the Qdrant collection before deleting it.
    QdrantLocal's delete_collection() alone can leave stale points in SQLite storage.
    """
    client = get_qdrant_client(storage_path=storage_path)
    if client.collection_exists(collection_name):
        client.delete(
            collection_name=collection_name,
            points_selector=qmodels.FilterSelector(filter=qmodels.Filter()),
        )
        client.delete_collection(collection_name)


def process_and_index_multiple_pdfs(
    file_inputs: List[Tuple[str, str]],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    storage_path: str = QDRANT_STORAGE_PATH
) -> Dict[str, Any]:
    """
    Processes and indexes multiple PDF files simultaneously.
    
    Args:
        file_inputs: List of tuples (file_path, display_filename).
        collection_name: Qdrant collection to store vectors in.
        storage_path: Path to Qdrant storage or ':memory:'.

    Returns:
        Dictionary with overall and per-document indexing metrics.
    """
    if not file_inputs:
        raise ValueError("No files provided for indexing.")

    all_tagged_pages: List[Document] = []
    doc_details: List[Dict[str, Any]] = []
    total_pages = 0

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Document] = []

    for doc_idx, (file_path, filename) in enumerate(file_inputs):
        loader = PyPDFLoader(file_path)
        raw_pages = loader.load()

        if not raw_pages:
            continue

        doc_pages_count = len(raw_pages)
        total_pages += doc_pages_count

        # Step 1: Prepend breadcrumbs to pages and normalize page numbers
        doc_tagged_pages = []
        for doc in raw_pages:
            raw_page_num = doc.metadata.get("page", 0)
            page_num = raw_page_num + 1  # 1-indexed for humans

            # Inject document name and page breadcrumbs directly into text
            content_with_header = (
                f"[Document: {filename} | Page {page_num}]\n"
                f"{doc.page_content.strip()}"
            )

            doc_tagged_pages.append(
                Document(
                    page_content=content_with_header,
                    metadata={
                        "source": filename,
                        "page": page_num,
                        "page_label": f"Page {page_num}",
                        "doc_index": doc_idx,
                    }
                )
            )

        # Step 2: Split into overlapping semantic chunks
        doc_chunks = text_splitter.split_documents(doc_tagged_pages)
        all_chunks.extend(doc_chunks)

        doc_details.append({
            "filename": filename,
            "pages": doc_pages_count,
            "chunks": len(doc_chunks),
        })

    if not all_chunks:
        raise ValueError("Could not extract any readable text from the uploaded PDFs.")

    # Step 3: Index into Qdrant
    embeddings = get_embeddings()
    client = get_qdrant_client(storage_path=storage_path)

    # Recreate collection to ensure clean fresh indexing without stale documents
    clear_collection(collection_name=collection_name, storage_path=storage_path)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(size=384, distance=qmodels.Distance.COSINE),
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    vector_store.add_documents(all_chunks)

    return {
        "status": "success",
        "total_documents": len(doc_details),
        "total_pages": total_pages,
        "total_chunks": len(all_chunks),
        "documents": doc_details,
    }


def process_and_index_pdf(
    file_path: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    storage_path: str = QDRANT_STORAGE_PATH
) -> Dict[str, Any]:
    """Single-PDF backward compatibility wrapper."""
    filename = os.path.basename(file_path)
    return process_and_index_multiple_pdfs(
        file_inputs=[(file_path, filename)],
        collection_name=collection_name,
        storage_path=storage_path
    )


def retrieve_relevant_chunks(
    query: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 8,
    storage_path: str = QDRANT_STORAGE_PATH
) -> List[Document]:
    """
    Intelligent Cross-Document Retrieval:
    - If user specifies a page, applies Qdrant payload filter on metadata.page.
    - Otherwise, executes multi-document semantic similarity search across all indexed PDFs.
    - Uses top_k=8 to ensure rich multi-document representation.
    """
    client = get_qdrant_client(storage_path=storage_path)
    embeddings = get_embeddings()

    if not client.collection_exists(collection_name):
        return []

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    target_page = extract_page_number_from_query(query)

    # Page-filtered search if user specifically queries a page number
    if target_page is not None:
        page_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.page",
                    match=qmodels.MatchValue(value=target_page)
                )
            ]
        )
        filtered_results = vector_store.similarity_search(
            query=query,
            k=top_k,
            filter=page_filter
        )
        if filtered_results:
            return filtered_results

    # Cross-document semantic similarity search
    return vector_store.similarity_search(query=query, k=top_k)


def answer_question(
    query: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    storage_path: str = QDRANT_STORAGE_PATH
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Hallucination-free multi-document RAG generation pipeline:
    1. Retrieves relevant context chunks across all uploaded PDFs.
    2. Builds strict zero-hallucination prompt.
    3. Generates grounded answer with exact source document and page citations.
    4. Returns answer and structured citations list.
    """
    docs = retrieve_relevant_chunks(
        query,
        collection_name=collection_name,
        top_k=8,
        storage_path=storage_path
    )

    if not docs:
        return (
            "Based on the provided documents, I could not find information about that. "
            "Please ensure your PDFs are indexed properly or rephrase your question.",
            []
        )

    # Format context with explicit Document and Page headers
    context_blocks = []
    sources = []

    for i, doc in enumerate(docs):
        page = doc.metadata.get("page", "Unknown")
        source_name = doc.metadata.get("source", "Unknown Document")
        snippet = doc.page_content.strip()

        context_blocks.append(f"--- Context Block {i+1} [{source_name} | Page {page}] ---\n{snippet}")
        sources.append({
            "chunk_id": i + 1,
            "source": source_name,
            "page": page,
            "snippet": snippet[:250] + "..." if len(snippet) > 250 else snippet
        })

    context_str = "\n\n".join(context_blocks)

    system_prompt = (
        "You are an expert, strictly factual, and hallucination-free Document Research Assistant.\n"
        "You have access to excerpts from one or more uploaded PDF documents.\n\n"
        "CRITICAL RULES (ZERO-HALLUCINATION POLICY):\n"
        "1. Answer the question STRICTLY and SOLELY based on the provided DOCUMENT CONTEXT below.\n"
        "2. Do NOT use outside knowledge, assume, extrapolate, or guess.\n"
        "3. If the answer cannot be found directly in the context, you MUST state:\n"
        "   \"Based on the provided documents, I could not find information about that.\"\n"
        "4. If the question asks to compare, contrast, or synthesize information across multiple documents, "
        "clearly distinguish which facts come from which document.\n"
        "5. CITE YOUR SOURCES: For EVERY key statement, point, or factual claim, you MUST cite the exact "
        "document name and page number in brackets, for example: [DocumentName.pdf, Page X] or [DocA.pdf, Page 2; DocB.pdf, Page 4].\n"
        "6. If asked about a specific question number (e.g. 'Question 12'), section (e.g. 'Section 5'), or page, "
        "extract and report the exact text faithfully."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "DOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION: {question}\n\nANSWER:")
    ])

    llm = get_llm(temperature=0.0)
    chain = prompt | llm | StrOutputParser()

    response_text = chain.invoke({
        "context": context_str,
        "question": query,
    })

    return response_text, sources
