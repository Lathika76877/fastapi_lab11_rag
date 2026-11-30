

from sqlalchemy import (
    Column,
    Integer,
    String,
    Boolean,
    DateTime,
    ForeignKey,
    JSON,
    Text,
    Float,
)
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

from .database import Base


# ==========================================
# USER MODEL
# ==========================================

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=False)
    role = Column(String, default="member")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    request_logs = relationship(
        "RequestLog",
        back_populates="user",
        cascade="all, delete-orphan"
    )

    document_chunks = relationship(
        "DocumentChunk",
        back_populates="uploader"
    )

    rag_eval_logs = relationship(
        "RagEvalLog",
        back_populates="user",
        cascade="all, delete-orphan"
    )


# ==========================================
# REQUEST LOG MODEL
# ==========================================

class RequestLog(Base):
    __tablename__ = "request_logs"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True
    )

    path = Column(String, nullable=False)
    method = Column(String, nullable=False)
    status_code = Column(Integer, nullable=False)

    timestamp = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    user = relationship("User", back_populates="request_logs")


# ==========================================
# DOCUMENT CHUNK MODEL
# ==========================================

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    source_filename = Column(String, nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, nullable=True)

    uploaded_by = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True
    )

    embedding = Column(Vector(384), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    uploader = relationship(
        "User",
        back_populates="document_chunks"
    )


# ==========================================
# LAB 11: RAG EVALUATION LOG MODEL
# ==========================================

class RagEvalLog(Base):
    __tablename__ = "rag_eval_logs"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    question = Column(Text, nullable=False)

    retrieved_chunks_json = Column(
        JSON,
        nullable=False,
        default=list
    )

    generated_answer = Column(Text, nullable=False)

    retrieval_latency_ms = Column(
        Float,
        nullable=False,
        default=0.0
    )

    total_latency_ms = Column(
        Float,
        nullable=False
    )

    relevance_score = Column(
        Integer,
        nullable=True
    )

    reviewer_notes = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    user = relationship(
        "User",
        back_populates="rag_eval_logs"
    )
