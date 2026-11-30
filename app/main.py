


import json
import logging
import redis
from sqlalchemy import func
from datetime import timedelta
from typing import List, Optional
from pathlib import Path as FilePath

from fastapi import (
    FastAPI,
    Depends,
    File,
    HTTPException,
    Path,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from . import crud, models, rag_service, schemas, security, milvus_benchmark
from .database import engine, get_db
from .middleware import AuthRequestLoggingMiddleware
from .cache import (
    redis_client,
    build_user_cache_key,
    USER_CACHE_TTL_SECONDS,
    invalidate_user_cache,
)


# Logging
logger = logging.getLogger("uvicorn.error")


# Enable PostgreSQL pgvector extension
from sqlalchemy import text

with engine.connect() as connection:
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    connection.commit()

# Create database tables
models.Base.metadata.create_all(bind=engine)


# OpenAPI tag metadata
TAGS_METADATA = [
    {
        "name": "Authentication",
        "description": (
            "OAuth2 Password Flow endpoints for exchanging user "
            "credentials for signed JWT Bearer tokens."
        ),
    },
    {
        "name": "Users",
        "description": (
            "User lifecycle management: self-registration, "
            "authenticated profile inspection, and CRUD operations."
        ),
    },
    {
        "name": "Monitoring",
        "description": (
            "Auth-aware request audit logs captured automatically "
            "by HTTP middleware."
        ),
    },
    {
        "name": "RAG Knowledge Base",
        "description": (
            "Document ingestion, recursive text chunking, "
            "pgvector indexing, and semantic retrieval."
        ),
    },
]


# Global API description
API_DESCRIPTION = """
### AI Engineering Track — Core Backend Service

This service provides **OAuth2-secured User Management** built with
FastAPI, PostgreSQL, SQLAlchemy, and Pydantic.

#### Authentication Workflow

1. Register an account via **`POST /users/`**.
2. Click the **Authorize** button or call **`POST /login`**
   with your email as `username` and password.
3. Protected endpoints automatically receive
   `Authorization: Bearer <token>`.
"""


# Initialize FastAPI with enriched metadata
app = FastAPI(
    title="AI Engineering Track — User & Auth API",
    description=API_DESCRIPTION,
    version="2.1.0",
    contact={
        "name": "AI Engineering & KMD Team",
        "email": "ai-track-support@example.com",
    },
    license_info={
        "name": "Internal Training License",
    },
    openapi_tags=TAGS_METADATA,
    docs_url=None,
    redoc_url="/redoc",
)


# Register request logging middleware
app.add_middleware(AuthRequestLoggingMiddleware)


# Static files configuration
BASE_DIR = FilePath(__file__).resolve().parent.parent

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)


# Custom Swagger UI
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html() -> HTMLResponse:

    html = get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="AI Track API Portal — Interactive Swagger Docs",
        swagger_favicon_url="/static/team-logo.svg",
        swagger_ui_parameters={
            "persistAuthorization": True,
            "displayRequestDuration": True,
            "filter": True,
            "docExpansion": "list",
        },
    )

    # Custom Swagger UI branding
    custom_branding = """
    <style>
        .swagger-ui .topbar {
            background-color: #0F172A;
            padding: 10px 0;
        }

        .swagger-ui .topbar .link img {
            display: none;
        }

        .swagger-ui .topbar .link::before {
            content: "";
            display: inline-block;
            width: 220px;
            height: 44px;
            background: url('/static/team-logo.svg')
                no-repeat center center;
            background-size: contain;
        }
    </style>
    """

    body = html.body.decode("utf-8").replace(
        "</head>",
        f"{custom_branding}</head>",
    )

    return HTMLResponse(content=body, status_code=200)


# 0. AUTHENTICATION: LOGIN & TOKEN ISSUANCE
@app.post(
    "/login",
    response_model=schemas.Token,
    tags=["Authentication"],
    summary="Authenticate user & issue JWT access token",
    description=(
        "Validates form-encoded email (`username`) and password "
        "credentials against PostgreSQL and returns a time-bound "
        "**JWT Bearer access token** valid for 30 minutes."
    ),
    responses={
        401: {
            "model": schemas.ErrorResponse,
            "description": "Invalid email or password",
        },
    },
)
def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = crud.authenticate_user(
        db,
        email=form_data.username,
        password=form_data.password,
    )

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token_expires = timedelta(
        minutes=security.ACCESS_TOKEN_EXPIRE_MINUTES
    )

    access_token = security.create_access_token(
        data={"sub": user.email},
        expires_delta=access_token_expires,
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }


# 1. PUBLIC REGISTRATION
@app.post(
    "/users/",
    response_model=schemas.UserResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Users"],
    summary="Register a new user account",
    description=(
        "Creates a new user record in PostgreSQL. Validates "
        "email uniqueness, hashes the plaintext password with "
        "**bcrypt**, and returns the sanitized user profile."
    ),
    responses={
        400: {
            "model": schemas.ErrorResponse,
            "description": "Email address already registered",
        },
    },
)
def create_user(
    user: schemas.UserCreate,
    db: Session = Depends(get_db),
):
    db_user = crud.get_user_by_email(db, email=user.email)

    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    return crud.create_user(db=db, user=user)


# 2. PROTECTED: CURRENT AUTHENTICATED USER
@app.get(
    "/users/me",
    response_model=schemas.UserResponse,
    tags=["Users"],
    summary="Get current authenticated user's profile",
    description=(
        "Decodes the active Bearer JWT token and returns "
        "the profile of the logged-in user."
    ),
    responses={
        401: {
            "model": schemas.ErrorResponse,
            "description": "Missing or invalid Bearer token",
        },
    },
)
def read_users_me(
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return current_user


# 3. PROTECTED: READ ALL USERS
@app.get(
    "/users/",
    response_model=List[schemas.UserResponse],
    tags=["Users"],
    summary="List registered users (paginated)",
    description=(
        "Retrieves a paginated list of users from PostgreSQL. "
        "Requires a valid Bearer token."
    ),
    responses={
        401: {
            "model": schemas.ErrorResponse,
            "description": "Unauthorized access",
        },
    },
)
def read_users(
    skip: int = Query(
        0,
        ge=0,
        description="Number of records to skip for pagination",
        examples=[0],
    ),
    limit: int = Query(
        100,
        ge=1,
        le=500,
        description="Maximum number of user records to return",
        examples=[25],
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return crud.get_users(db, skip=skip, limit=limit)


# 4. PROTECTED: READ SINGLE USER WITH REDIS CACHING
@app.get(
    "/users/{user_id}",
    response_model=schemas.UserResponse,
    tags=["Users"],
    summary="Retrieve a specific user by ID",
    description=(
        "Retrieves a user profile using Redis cache-aside logic. "
        "Returns cached data when available; otherwise fetches "
        "from PostgreSQL and stores it in Redis for 300 seconds."
    ),
    responses={
        401: {
            "model": schemas.ErrorResponse,
            "description": "Unauthorized access",
        },
        404: {
            "model": schemas.ErrorResponse,
            "description": "User ID not found",
        },
    },
)
def read_user(
    response: Response,
    user_id: int = Path(
        ...,
        gt=0,
        description="Unique integer ID of the user",
        examples=[1],
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    cache_key = build_user_cache_key(user_id)
    cache_available = True

    # Step 1: Check Redis cache
    try:
        cached_payload = redis_client.get(cache_key)

        if cached_payload:
            try:
                cached_user = json.loads(cached_payload)
                response.headers["X-Cache"] = "HIT"
                return cached_user
            except (json.JSONDecodeError, TypeError):
                logger.warning(
                    "Invalid cached data for user_id=%s",
                    user_id,
                )

    except redis.RedisError as exc:
        cache_available = False
        logger.warning("Redis read failed: %s", exc)

    # Step 2: Cache miss or Redis unavailable.
    # Fetch user from PostgreSQL.
    db_user = crud.get_user(db, user_id=user_id)

    if db_user is None:
        response.headers["X-Cache"] = (
            "BYPASS" if not cache_available else "MISS"
        )
        raise HTTPException(
            status_code=404,
            detail="User not found",
        )

    # Step 3: Store the user profile in Redis
    if cache_available:
        try:
            user_data = (
                schemas.UserResponse
                .model_validate(db_user)
                .model_dump(mode="json")
            )

            redis_client.setex(
                cache_key,
                USER_CACHE_TTL_SECONDS,
                json.dumps(user_data),
            )

            response.headers["X-Cache"] = "MISS"

        except (redis.RedisError, ValueError, TypeError) as exc:
            logger.warning("Redis cache write failed: %s", exc)
            response.headers["X-Cache"] = "BYPASS"

    else:
        response.headers["X-Cache"] = "BYPASS"

    return db_user


# 5. PROTECTED: UPDATE USER AND INVALIDATE CACHE
@app.patch(
    "/users/{user_id}",
    response_model=schemas.UserResponse,
    tags=["Users"],
    summary="Partially update an existing user",
    description=(
        "Updates only the fields supplied in the JSON payload "
        "(`email`, `full_name`, `role`, or `is_active`). "
        "Invalidates the corresponding Redis cache entry."
    ),
    responses={
        400: {
            "model": schemas.ErrorResponse,
            "description": "Updated email already in use",
        },
        401: {
            "model": schemas.ErrorResponse,
            "description": "Unauthorized access",
        },
        404: {
            "model": schemas.ErrorResponse,
            "description": "User ID not found",
        },
    },
)
def update_user(
    user_update: schemas.UserUpdate,
    user_id: int = Path(
        ...,
        gt=0,
        description="Unique integer ID of the user to update",
        examples=[1],
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    db_user = crud.get_user(db, user_id=user_id)

    if db_user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found",
        )

    if user_update.email and user_update.email != db_user.email:
        if crud.get_user_by_email(db, email=user_update.email):
            raise HTTPException(
                status_code=400,
                detail="Email already in use",
            )

    updated_user = crud.update_user(
        db=db,
        db_user=db_user,
        user_update=user_update,
    )

    # Invalidate cache after successful update
    invalidate_user_cache(user_id)

    return updated_user


# 6. PROTECTED: DELETE USER AND INVALIDATE CACHE
@app.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Users"],
    summary="Delete a user account",
    description=(
        "Permanently deletes the user record matching "
        "`user_id` from PostgreSQL and invalidates its Redis cache."
    ),
    responses={
        401: {
            "model": schemas.ErrorResponse,
            "description": "Unauthorized access",
        },
        404: {
            "model": schemas.ErrorResponse,
            "description": "User ID not found",
        },
    },
)
def delete_user(
    user_id: int = Path(
        ...,
        gt=0,
        description="Unique integer ID of the user to delete",
        examples=[1],
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    db_user = crud.get_user(db, user_id=user_id)

    if db_user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found",
        )

    crud.delete_user(db=db, db_user=db_user)

    # Invalidate cache after successful deletion
    invalidate_user_cache(user_id)

    return None


# 7. PROTECTED: INSPECT AUTHENTICATED REQUEST AUDIT LOGS
@app.get(
    "/logs/",
    response_model=List[schemas.RequestLogResponse],
    tags=["Monitoring"],
    summary="Retrieve authenticated request audit logs",
    description=(
        "Returns recent HTTP requests made by authenticated users, "
        "recorded automatically by the request logging middleware."
    ),
    responses={
        401: {
            "model": schemas.ErrorResponse,
            "description": "Unauthorized access",
        },
    },
)
def read_request_logs(
    user_id: Optional[int] = Query(
        None,
        gt=0,
        description="Optional filter to view logs for a specific user ID",
        examples=[1],
    ),
    skip: int = Query(
        0,
        ge=0,
        description="Number of log records to skip",
        examples=[0],
    ),
    limit: int = Query(
        50,
        ge=1,
        le=200,
        description="Maximum number of log records to return",
        examples=[20],
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return crud.get_request_logs(
        db,
        skip=skip,
        limit=limit,
        user_id=user_id,
    )



# ==========================================
# 8. PROTECTED: RAG DOCUMENT INGESTION
# ==========================================

@app.post(
    "/rag/ingest",
    response_model=schemas.IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["RAG Knowledge Base"],
    summary="Upload, chunk and embed a document into pgvector",
)
async def ingest_document_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    chunks = await rag_service.ingest_document(
        db=db,
        file=file,
        user_id=current_user.id,
    )

    sample_previews = [
        schemas.ChunkPreview(
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            metadata_json=chunk.metadata_json,
        )
        for chunk in chunks[:3]
    ]

    return schemas.IngestResponse(
        source_filename=file.filename or "untitled.txt",
        chunks_indexed=len(chunks),
        embedding_dimension=rag_service.EMBEDDING_DIM,
        sample_chunks=sample_previews,
    )


# ==========================================
# 9. PROTECTED: RAG SEMANTIC VECTOR SEARCH
# ==========================================

@app.post(
    "/rag/search",
    response_model=schemas.VectorSearchResponse,
    tags=["RAG Knowledge Base"],
    summary="Retrieve semantically similar document chunks",
)
def search_knowledge_base(
    payload: schemas.VectorSearchRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    matches = rag_service.search_similar_chunks(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        source_filename=payload.source_filename,
    )

    return schemas.VectorSearchResponse(
        query=payload.query,
        results=matches,
    )

# ============================================================
# LAB 11: PROTECTED RAG QUESTION ANSWERING
# ============================================================

@app.post(
    "/rag/ask",
    response_model=schemas.AskResponse,
    tags=["RAG Knowledge Base"],
    summary="Ask a question using the uploaded knowledge base",
)
def ask_knowledge_base(
    payload: schemas.AskRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return rag_service.answer_question(
        db=db,
        question=payload.question,
        user_id=current_user.id,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        source_filename=payload.source_filename,
    )

# ============================================================
# LAB 11: GET RAG EVALUATION LOGS
# ============================================================

@app.get(
    "/rag/evals",
    tags=["RAG Evaluation"],
    summary="Retrieve RAG evaluation traces",
)
def get_rag_evaluations(
    unrated_only: bool = Query(
        False,
        description="Return only evaluations without a relevance score",
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    query = db.query(models.RagEvalLog)

    if unrated_only:
        query = query.filter(
            models.RagEvalLog.relevance_score.is_(None)
        )

    evaluations = (
        query
        .order_by(models.RagEvalLog.created_at.desc())
        .all()
    )

    average_score = (
    db.query(func.avg(models.RagEvalLog.relevance_score))
    .filter(models.RagEvalLog.relevance_score.isnot(None))
    .scalar()
)

    return {
        "total_evaluations": len(evaluations),
        "average_relevance_score": (
            round(float(average_score), 2)
            if average_score is not None
            else None
        ),
        "evaluations": [
            {
                "id": item.id,
                "user_id": item.user_id,
                "question": item.question,
                "retrieved_chunks": item.retrieved_chunks_json,
                "generated_answer": item.generated_answer,
                "retrieval_latency_ms": item.retrieval_latency_ms,
                "total_latency_ms": item.total_latency_ms,
                "relevance_score": item.relevance_score,
                "reviewer_notes": item.reviewer_notes,
                "created_at": item.created_at,
            }
            for item in evaluations
        ],
    }

# ============================================================
# LAB 11: MANUALLY SCORE A RAG EVALUATION
# ============================================================

@app.patch(
    "/rag/evals/{eval_id}/score",
    tags=["RAG Evaluation"],
    summary="Submit a manual relevance score for a RAG response",
)
def score_rag_evaluation(
    eval_id: int = Path(..., gt=0),
    payload: schemas.EvalScoreUpdate = ...,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    evaluation = (
        db.query(models.RagEvalLog)
        .filter(models.RagEvalLog.id == eval_id)
        .first()
    )

    if evaluation is None:
        raise HTTPException(
            status_code=404,
            detail="RAG evaluation record not found",
        )

    evaluation.relevance_score = payload.relevance_score
    evaluation.reviewer_notes = payload.reviewer_notes

    db.commit()
    db.refresh(evaluation)

    return {
        "message": "Evaluation score updated successfully",
        "eval_id": evaluation.id,
        "relevance_score": evaluation.relevance_score,
        "reviewer_notes": evaluation.reviewer_notes,
    }

@app.post(
    "/rag/benchmark/compare",
    response_model=schemas.VectorStoreBenchmarkResult,
    tags=["RAG Evaluation"]
)
def compare_vector_stores(
    payload: schemas.BenchmarkRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_user)
):
    try:
        result = milvus_benchmark.run_side_by_side_benchmark(
            db=db,
            test_queries=payload.test_queries,
            top_k=payload.top_k,
            source_filename=payload.source_filename
        )
        return result

    except Exception as exc:
        logger.exception("Vector store benchmark failed")
        raise HTTPException(
            status_code=500,
            detail=f"Vector store benchmark failed: {str(exc)}"
        )