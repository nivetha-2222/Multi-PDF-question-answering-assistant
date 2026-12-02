"""
Multi-PDF End-to-End Test Suite:
1. Generates 2 distinct sample PDFs with different topics, sections, and questions.
2. Ingests and indexes both PDFs simultaneously into Qdrant.
3. Tests cross-document synthesis.
4. Tests document and page-specific retrieval.
5. Tests strict zero-hallucination guardrail on unanswerable queries.
"""
import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from rag_pipeline import process_and_index_multiple_pdfs, answer_question


def create_doc1(file_path: str):
    """Creates Document 1: AI Healthcare & Triage"""
    c = canvas.Canvas(file_path, pagesize=letter)
    
    # Page 1
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 750, "Document 1: Artificial Intelligence in Healthcare Triage")
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 710, "Section 1: Automated Clinical Triage")
    c.setFont("Helvetica", 10)
    c.drawString(50, 680, "This document focuses on emergency department workflows and patient acuity assessment.")
    c.drawString(50, 660, "The primary goal is cutting emergency room wait times by 40% using triage algorithms.")
    c.drawString(50, 620, "Question 1: What percentage reduction in ER wait times is targeted by triage algorithms?")
    c.drawString(50, 600, "Answer 1: The triage system targets a 40% reduction in emergency room wait times.")
    c.showPage()
    
    # Page 2
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 750, "Section 2: Vector Search Integration")
    c.setFont("Helvetica", 10)
    c.drawString(50, 710, "Page 2 covers privacy-compliant patient search using Qdrant vector database.")
    c.drawString(50, 690, "Qdrant is chosen for its on-premises payload filtering and HIPAA compliance.")
    c.drawString(50, 670, "All diagnostic embeddings are encrypted at rest.")
    c.showPage()
    
    c.save()
    print(f"Created Doc 1 at: {file_path}")


def create_doc2(file_path: str):
    """Creates Document 2: Oncology Clinical Trials & Drug Discovery"""
    c = canvas.Canvas(file_path, pagesize=letter)
    
    # Page 1
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 750, "Document 2: Accelerating Oncology Clinical Trials")
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 710, "Section 1: Patient Matching for Cancer Therapies")
    c.setFont("Helvetica", 10)
    c.drawString(50, 680, "This document analyzes genomic sequencing protocols for matching cancer patients to trials.")
    c.drawString(50, 660, "Key objective: Accelerating Phase II drug discovery timelines from 5 years to 2.5 years.")
    c.drawString(50, 620, "Question 2: What is the targeted timeline for Phase II drug discovery?")
    c.drawString(50, 600, "Answer 2: The targeted timeline is reduced from 5 years to 2.5 years.")
    c.showPage()
    
    # Page 2
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 750, "Section 2: Federated Multi-Hospital Collaboration")
    c.setFont("Helvetica", 10)
    c.drawString(50, 710, "Page 2 outlines the multi-site collaboration protocol across 50 international research hospitals.")
    c.drawString(50, 690, "Federated learning ensures patient raw genetic data never leaves hospital firewalls.")
    c.showPage()
    
    c.save()
    print(f"Created Doc 2 at: {file_path}")


def main():
    doc1_path = "doc1_ai_healthcare.pdf"
    doc2_path = "doc2_clinical_trials.pdf"

    create_doc1(doc1_path)
    create_doc2(doc2_path)

    test_storage = "./test_qdrant_storage"
    print("\n--- Step 1: Indexing Multiple PDFs into Qdrant ---")
    file_inputs = [
        (doc1_path, "doc1_ai_healthcare.pdf"),
        (doc2_path, "doc2_clinical_trials.pdf"),
    ]
    stats = process_and_index_multiple_pdfs(file_inputs, storage_path=test_storage)
    print("Multi-Doc Indexing Stats:", stats)

    test_queries = [
        # Query 1: Cross-Document Synthesis
        "Compare the primary goals of doc1_ai_healthcare.pdf and doc2_clinical_trials.pdf.",
        
        # Query 2: Page-Specific Query
        "What is covered on page 2?",
        
        # Query 3: Multi-Document Question Lookups
        "What is the answer to question 1 and question 2?",
        
        # Query 4: Hallucination Test (Must say not found)
        "What is the capital city of France and the population of Mars according to the documents?"
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"QUERY: {q}")
        print(f"{'='*60}")
        answer, sources = answer_question(q, storage_path=test_storage)
        print(f"ANSWER:\n{answer}\n")
        print("RETRIEVED SOURCES:")
        for s in sources:
            print(f"- [{s['source']} | Page {s['page']}]: {s['snippet'][:90]}...")


if __name__ == "__main__":
    main()
