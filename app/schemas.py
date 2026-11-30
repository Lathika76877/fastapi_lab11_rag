
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ==========================================
# AUTHENTICATION & USER MANAGEMENT
# ==========================================

class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error explanation")

    model_config = ConfigDict(
        json_schema_extra={"example": {"detail": "User not found"}}
    )


class UserBase(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=100)
    role: str = Field(default="member")
    is_active: bool = Field(default=True)


class UserCreate(UserBase):
    password: str = Field(..., min_length=8)


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = None
    full_name: Optional[str] = Field(None, min_length=2, max_length=100)
    role: Optional[str] = None
    is_active: Optional[bool] = None


class UserResponse(UserBase):
    id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    email: Optional[str] = None


class RequestLogResponse(BaseModel):
    id: int
    user_id: int
    path: str
    method: str
    status_code: int
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# LAB 8: RAG DOCUMENT INGESTION
# ==========================================

class ChunkPreview(BaseModel):
    chunk_index: int
    content: str
    metadata_json: Dict[str, Any]


class IngestResponse(BaseModel):
    source_filename: str
    chunks_indexed: int
    embedding_dimension: int = 384
    sample_chunks: List[ChunkPreview]


class VectorSearchRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=3, ge=1, le=20)
    source_filename: Optional[str] = None


class RetrievedChunk(BaseModel):
    id: int
    source_filename: str
    chunk_index: int
    content: str
    metadata_json: Dict[str, Any]
    similarity_score: float


class VectorSearchResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]


# ==========================================
# LAB 9: GROUNDED RAG
# ==========================================

class AskRequest(BaseModel):
    question: str = Field(..., min_length=5)
    top_k: int = Field(default=3, ge=1, le=10)
    min_similarity: float = Field(default=0.30, ge=0.0, le=1.0)
    source_filename: Optional[str] = None


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[RetrievedChunk]
    model_used: str
    latency_ms: float

    model_config = ConfigDict(protected_namespaces=())


# ==========================================
# LAB 11: RAG EVALUATION & HUMAN SCORING
# ==========================================

class EvalScoreUpdate(BaseModel):
    relevance_score: int = Field(
        ...,
        ge=1,
        le=5,
        description="1=Incorrect, 3=Partial, 5=Accurate and grounded",
        examples=[5],
    )

    reviewer_notes: Optional[str] = Field(
        None,
        description="Reviewer comments on retrieval and answer quality",
    )


class RagEvalResponse(BaseModel):
    id: int
    user_id: int
    question: str
    retrieved_chunks_json: List[Dict[str, Any]]
    generated_answer: str
    retrieval_latency_ms: float
    total_latency_ms: float
    relevance_score: Optional[int] = None
    reviewer_notes: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# LAB 11: VECTOR DATABASE BENCHMARK
# ==========================================

class VectorStoreBenchmarkResult(BaseModel):
    queries_tested: int
    chunks_indexed: int
    pgvector_avg_latency_ms: float
    milvus_avg_latency_ms: float
    top1_agreement_rate: float = Field(
        ...,
        description="Fraction of queries where both stores returned the same top-1 chunk",
    )
    sample_comparison: List[Dict[str, Any]]

class BenchmarkRequest(BaseModel):
    test_queries: List[str] = Field(
        ...,
        min_length=1,
        description="Questions used to compare pgvector and Milvus"
    )
    top_k: int = Field(default=3, ge=1, le=10)
    source_filename: Optional[str] = None