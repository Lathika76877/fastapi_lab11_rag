


import io
import os
import time

from typing import List, Dict, Any, Optional, Tuple

from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from sqlalchemy.orm import Session

from . import models


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")


# ============================================================
# INITIALIZE EMBEDDING MODEL
# ============================================================

embeddings_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ============================================================
# TEXT CHUNKING CONFIGURATION
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", ". ", " ", ""],
)


# ============================================================
# LAB 8: DOCUMENT TEXT EXTRACTION
# ============================================================

async def extract_text_from_upload(
    file: UploadFile,
) -> List[Tuple[str, Dict[str, Any]]]:

    filename = file.filename or "untitled.txt"
    ext = filename.lower().split(".")[-1]

    raw_bytes = await file.read()

    if not raw_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty",
        )

    if ext in {"txt", "md"}:
        text_content = raw_bytes.decode(
            "utf-8",
            errors="ignore",
        )

        return [
            (
                text_content,
                {
                    "source": filename,
                    "file_type": ext,
                    "page": 1,
                },
            )
        ]

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []

        for idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            if page_text.strip():
                pages.append(
                    (
                        page_text,
                        {
                            "source": filename,
                            "file_type": "pdf",
                            "page": idx,
                        },
                    )
                )

        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in PDF",
            )

        return pages

    raise HTTPException(
        status_code=400,
        detail="Unsupported file type. Upload .txt, .md, or .pdf files.",
    )


# ============================================================
# LAB 8: DOCUMENT INGESTION AND EMBEDDING
# ============================================================

async def ingest_document(
    db: Session,
    file: UploadFile,
    user_id: int,
) -> List[models.DocumentChunk]:

    pages = await extract_text_from_upload(file)
    filename = file.filename or "untitled.txt"

    chunk_texts: List[str] = []
    chunk_metadatas: List[Dict[str, Any]] = []

    global_idx = 0

    for page_text, base_meta in pages:
        splits = text_splitter.split_text(page_text)

        for split in splits:
            if split.strip():
                meta = {
                    **base_meta,
                    "chunk_index": global_idx,
                    "char_count": len(split),
                }

                chunk_texts.append(split)
                chunk_metadatas.append(meta)
                global_idx += 1

    if not chunk_texts:
        raise HTTPException(
            status_code=400,
            detail="Document produced zero valid text chunks",
        )

    vectors = embeddings_model.embed_documents(chunk_texts)

    db_chunks = [
        models.DocumentChunk(
            source_filename=filename,
            chunk_index=meta["chunk_index"],
            content=chunk_text,
            metadata_json=meta,
            uploaded_by=user_id,
            embedding=vector,
        )
        for chunk_text, meta, vector in zip(
            chunk_texts,
            chunk_metadatas,
            vectors,
        )
    ]

    try:
        db.add_all(db_chunks)
        db.commit()

        for chunk in db_chunks:
            db.refresh(chunk)

    except Exception:
        db.rollback()
        raise

    return db_chunks


# ============================================================
# LAB 8: PGVECTOR SEMANTIC SEARCH
# ============================================================

def search_similar_chunks(
    db: Session,
    query: str,
    top_k: int = 3,
    source_filename: Optional[str] = None,
) -> List[Dict[str, Any]]:

    query_vector = embeddings_model.embed_query(query)

    distance_expr = (
        models.DocumentChunk.embedding.cosine_distance(query_vector)
    )

    stmt = db.query(
        models.DocumentChunk,
        distance_expr.label("distance"),
    )

    if source_filename:
        stmt = stmt.filter(
            models.DocumentChunk.source_filename == source_filename
        )

    rows = (
        stmt
        .order_by(distance_expr.asc())
        .limit(top_k)
        .all()
    )

    results = []

    for chunk, distance in rows:
        similarity = round(
            max(0.0, 1.0 - float(distance)),
            4,
        )

        results.append(
            {
                "id": chunk.id,
                "source_filename": chunk.source_filename,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "metadata_json": chunk.metadata_json,
                "similarity_score": similarity,
            }
        )

    return results


# ============================================================
# LAB 9: GROUNDED RAG SYSTEM PROMPT
# ============================================================

RAG_SYSTEM_PROMPT = """
You are a precise enterprise knowledge assistant.

Answer the user's question using ONLY the verified context
chunks provided below.

Strict Rules:

1. Do not use outside knowledge or speculate.
2. If the context does not contain sufficient information,
respond exactly with:

"I do not have enough information in the uploaded knowledge
base to answer that question."

3. Cite the source filename and chunk index inline when
stating facts. Example:
[engineering_policy.md, Chunk #0]

4. Keep the answer clear, structured, and concise.

Context Chunks:
{context}
"""


rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


# ============================================================
# LAB 9: OPENAI LLM CONFIGURATION
# ============================================================

def _get_llm() -> ChatOpenAI:

    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if (
        not api_key
        or api_key == "sk-your-openai-api-key-here"
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "OPENAI_API_KEY is not configured. "
                "Set a valid key in .env and restart the API container."
            ),
        )

    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=0.0,
        api_key=api_key,
    )


# ============================================================
# LAB 9: FORMAT RETRIEVED CONTEXT
# ============================================================

def format_context_for_llm(
    chunks: List[Dict[str, Any]],
) -> str:

    formatted_blocks = []

    for chunk in chunks:
        header = (
            f"[Source: {chunk['source_filename']} | "
            f"Chunk #{chunk['chunk_index']} | "
            f"Similarity: {chunk['similarity_score']}]"
        )

        formatted_blocks.append(
            f"{header}\n{chunk['content']}"
        )

    return "\n\n---\n\n".join(formatted_blocks)


# ============================================================
# LAB 11: SAVE RAG EVALUATION TRACE
# ============================================================

def _log_rag_evaluation(
    db: Session,
    user_id: int,
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    generated_answer: str,
    retrieval_latency_ms: float,
    total_latency_ms: float,
) -> None:

    evaluation = models.RagEvalLog(
        user_id=user_id,
        question=question,
        retrieved_chunks_json=retrieved_chunks,
        generated_answer=generated_answer,
        retrieval_latency_ms=retrieval_latency_ms,
        total_latency_ms=total_latency_ms,
    )

    try:
        db.add(evaluation)
        db.commit()

    except Exception as exc:
        db.rollback()
        print(f"RAG evaluation logging failed: {exc}")


# ============================================================
# LAB 11: RAG QUESTION ANSWERING WITH EVALUATION LOGGING
# ============================================================

def answer_question(
    db: Session,
    question: str,
    user_id: int,
    top_k: int = 3,
    min_similarity: float = 0.30,
    source_filename: Optional[str] = None,
) -> Dict[str, Any]:

    start_time = time.perf_counter()

    # Step 1: Retrieve relevant chunks from pgvector
    retrieval_start = time.perf_counter()

    raw_matches = search_similar_chunks(
        db=db,
        query=question,
        top_k=top_k,
        source_filename=source_filename,
    )

    retrieval_latency_ms = round(
        (time.perf_counter() - retrieval_start) * 1000,
        2,
    )

    # Step 2: Apply similarity threshold
    qualified_chunks = [
        chunk
        for chunk in raw_matches
        if chunk["similarity_score"] >= min_similarity
    ]

    # Step 3: Abstain if no relevant context exists
    if not qualified_chunks:

        abstention_answer = (
            "I do not have enough information in the uploaded "
            "knowledge base to answer that question."
        )

        elapsed_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

        _log_rag_evaluation(
            db=db,
            user_id=user_id,
            question=question,
            retrieved_chunks=qualified_chunks,
            generated_answer=abstention_answer,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=elapsed_ms,
        )

        return {
            "question": question,
            "answer": abstention_answer,
            "citations": [],
            "model_used": LLM_MODEL_NAME,
            "latency_ms": elapsed_ms,
        }

    # Step 4: Prepare context
    context_text = format_context_for_llm(
        qualified_chunks
    )

    # Step 5: Initialize LLM and LCEL chain
    llm = _get_llm()

    rag_chain = (
        rag_prompt
        | llm
        | StrOutputParser()
    )

    # Step 6: Generate grounded answer
    try:
        answer_text = rag_chain.invoke(
            {
                "context": context_text,
                "question": question,
            }
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM generation failed: {exc}",
        )

    # Step 7: Calculate total latency
    elapsed_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2,
    )

    final_answer = answer_text.strip()

    # Step 8: Save evaluation trace
    _log_rag_evaluation(
        db=db,
        user_id=user_id,
        question=question,
        retrieved_chunks=qualified_chunks,
        generated_answer=final_answer,
        retrieval_latency_ms=retrieval_latency_ms,
        total_latency_ms=elapsed_ms,
    )

    # Step 9: Return answer and citations
    return {
        "question": question,
        "answer": final_answer,
        "citations": qualified_chunks,
        "model_used": LLM_MODEL_NAME,
        "latency_ms": elapsed_ms,
    }
