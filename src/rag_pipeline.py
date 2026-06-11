"""
RAG pipeline for ClinicalPulse.

Architecture:
  Clinical notes → section-aware text splitting → sentence-transformer embeddings
  → ChromaDB vector store → LangChain retrieval chain → contextualized response

LLM response generation is optional: set ANTHROPIC_API_KEY or OPENAI_API_KEY
in a .env file to enable AI-generated summaries. Without an API key the pipeline
returns the retrieved context passages with full citations.
"""

import json
import os
import textwrap
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(ROOT, "chroma_db")
RAW_DIR    = os.path.join(ROOT, "data", "raw")

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION  = "clinical_notes"


# ── Embedding & Vector Store ───────────────────────────────────────────────────

def _get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_vectorstore(embeddings):
    from langchain_chroma import Chroma
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


# ── Text Splitting ────────────────────────────────────────────────────────────

SECTION_HEADERS = [
    "CHIEF COMPLAINT", "HISTORY OF PRESENT ILLNESS", "PAST MEDICAL HISTORY",
    "SOCIAL HISTORY", "HOSPITAL COURSE", "DISCHARGE CONDITION",
    "DISCHARGE DISPOSITION", "DISCHARGE MEDICATIONS", "FOLLOW-UP INSTRUCTIONS",
    "RISK FACTORS FOR READMISSION",
]


def _split_note_by_section(note_text: str) -> list[dict]:
    """Split a discharge summary into named sections."""
    from langchain_core.documents import Document

    lines   = note_text.split("\n")
    sections = []
    current_section = "HEADER"
    current_lines   = []

    for line in lines:
        stripped = line.strip().upper().rstrip(":")
        if any(stripped.startswith(h) for h in SECTION_HEADERS):
            if current_lines:
                sections.append((current_section, "\n".join(current_lines).strip()))
            current_section = stripped
            current_lines   = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, "\n".join(current_lines).strip()))

    return [(sec, body) for sec, body in sections if body]


def _build_documents(notes: dict) -> list:
    from langchain_core.documents import Document

    docs = []
    for note_id, note_data in notes.items():
        sections = _split_note_by_section(note_data["text"])
        for section_name, body in sections:
            if len(body) < 30:
                continue
            docs.append(Document(
                page_content=body,
                metadata={
                    "note_id":      note_id,
                    "admission_id": note_data["admission_id"],
                    "patient_id":   note_data["patient_id"],
                    "drg_group":    note_data["drg_group"],
                    "readmitted":   str(note_data["readmitted"]),
                    "compliance":   note_data["compliance"],
                    "section":      section_name,
                    "source":       f"{note_data['patient_id']} — {section_name}",
                },
            ))
    return docs


# ── Index Builder ─────────────────────────────────────────────────────────────

def build_index(notes: dict = None, force: bool = False) -> "Chroma":
    from langchain_chroma import Chroma

    embeddings = _get_embeddings()

    # Check if index already exists and has data
    if not force and os.path.exists(CHROMA_DIR):
        vs = _get_vectorstore(embeddings)
        try:
            if vs._collection.count() > 0:
                print(f"[RAG] Loaded existing index ({vs._collection.count()} chunks)")
                return vs
        except Exception:
            pass

    if notes is None:
        notes_path = os.path.join(RAW_DIR, "notes.json")
        with open(notes_path) as f:
            notes = json.load(f)

    print(f"[RAG] Building index from {len(notes)} notes...")
    docs = _build_documents(notes)
    print(f"[RAG] Created {len(docs)} document chunks")

    # Batch insert to avoid memory spikes
    os.makedirs(CHROMA_DIR, exist_ok=True)
    vs = _get_vectorstore(embeddings)

    # Clear existing
    try:
        vs._collection.delete(where={"drg_group": {"$ne": "__placeholder__"}})
    except Exception:
        pass

    batch_size = 500
    for i in range(0, len(docs), batch_size):
        batch = docs[i: i + batch_size]
        vs.add_documents(batch)
        print(f"[RAG] Indexed {min(i+batch_size, len(docs))}/{len(docs)} chunks")

    print("[RAG] Index built and persisted.")
    return vs


# ── Retrieval ─────────────────────────────────────────────────────────────────

class ClinicalRAG:
    def __init__(self, vectorstore=None):
        if vectorstore is None:
            vectorstore = build_index()
        self.vs = vectorstore
        self._llm = self._load_llm()

    def _load_llm(self):
        """Load LLM if API key is configured, else return None."""
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                from langchain_anthropic import ChatAnthropic
                return ChatAnthropic(model="claude-sonnet-4-6", max_tokens=1024)
            except ImportError:
                pass
        if os.getenv("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI
                return ChatOpenAI(model="gpt-4o-mini", temperature=0)
            except ImportError:
                pass
        return None

    def retrieve(self, query: str, k: int = 5,
                 drg_filter: Optional[str] = None,
                 compliance_filter: Optional[str] = None) -> list:
        """Return top-k relevant note chunks with metadata."""
        where = {}
        if drg_filter and drg_filter != "All":
            where["drg_group"] = drg_filter
        if compliance_filter and compliance_filter != "All":
            where["compliance"] = compliance_filter

        retriever = self.vs.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k, **({"filter": where} if where else {})},
        )
        return retriever.invoke(query)

    def query(self, question: str, k: int = 5,
              drg_filter: Optional[str] = None,
              compliance_filter: Optional[str] = None) -> dict:
        """
        Run the full RAG pipeline.
        Returns retrieved docs + an AI-generated answer (if LLM configured)
        or a structured context summary (fallback).
        """
        docs = self.retrieve(question, k=k, drg_filter=drg_filter,
                             compliance_filter=compliance_filter)

        context_blocks = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            block = (
                f"[Source {i}] Patient: {m.get('patient_id','?')} | "
                f"DRG: {m.get('drg_group','?')} | "
                f"Section: {m.get('section','?')} | "
                f"Compliance: {m.get('compliance','?')} | "
                f"Readmitted: {'Yes' if m.get('readmitted')=='1' else 'No'}\n"
                f"{doc.page_content}"
            )
            context_blocks.append(block)
        context_str = "\n\n---\n\n".join(context_blocks)

        if self._llm:
            answer = self._generate_with_llm(question, context_str)
        else:
            answer = self._structured_fallback(question, docs)

        return {
            "answer":   answer,
            "sources":  docs,
            "context":  context_str,
            "llm_used": self._llm is not None,
        }

    def _generate_with_llm(self, question: str, context: str) -> str:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        prompt = ChatPromptTemplate.from_template(
            "You are a clinical analytics assistant. Use ONLY the following clinical note excerpts "
            "to answer the question. Cite patient IDs and note sections explicitly.\n\n"
            "CLINICAL NOTES:\n{context}\n\n"
            "QUESTION: {question}\n\n"
            "Provide a concise, evidence-based answer with citations:"
        )
        chain = prompt | self._llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})

    def _structured_fallback(self, question: str, docs: list) -> str:
        if not docs:
            return "No relevant clinical note passages found for this query."

        lines = [
            f"Found {len(docs)} relevant note passage(s):\n",
        ]
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            preview = doc.page_content[:280].replace("\n", " ")
            lines.append(
                f"  [{i}] **{m.get('patient_id','?')}** | {m.get('drg_group','?')} | "
                f"{m.get('section','?')} | Compliance: {m.get('compliance','?')}\n"
                f"       → \"{preview}...\"\n"
            )
        lines.append(
            "\n_To enable AI-generated narrative summaries, add ANTHROPIC_API_KEY "
            "or OPENAI_API_KEY to a `.env` file in the project root._"
        )
        return "\n".join(lines)

    def get_similar_patients(self, drg_group: str, k: int = 8) -> list:
        """Retrieve notes from similar patients (same DRG) for patient deep-dive."""
        query = f"readmission risk factors complications discharge {drg_group}"
        return self.retrieve(query, k=k, drg_filter=drg_group)
