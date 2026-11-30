
import time
from typing import Any, Dict, List, Optional

from pymilvus import MilvusClient
from sqlalchemy.orm import Session

from . import models, rag_service


# ============================================================
# MILVUS CONFIGURATION
# ============================================================

MILVUS_URI = "/tmp/ai_track_milvus_bench.db"

COLLECTION_NAME = "rag_benchmark_chunks"


# ============================================================
# SYNC POSTGRESQL PGVECTOR DATA TO MILVUS
# ============================================================

def sync_pgvector_to_milvus(db: Session) -> int:
    """
    Copy existing PostgreSQL document chunks and embeddings
    into a fresh Milvus Lite collection.
    """

    chunks = db.query(models.DocumentChunk).all()

    if not chunks:
        return 0

    client = MilvusClient(uri=MILVUS_URI)

    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        dimension=rag_service.EMBEDDING_DIM,
        metric_type="COSINE",
        auto_id=False,
    )

    records = [
        {
            "id": chunk.id,
            "vector": list(chunk.embedding),
            "source_filename": chunk.source_filename,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content[:1000],
        }
        for chunk in chunks
    ]

    client.insert(
        collection_name=COLLECTION_NAME,
        data=records,
    )

    return len(records)


# ============================================================
# PGVECTOR VS MILVUS SIDE-BY-SIDE BENCHMARK
# ============================================================

def run_side_by_side_benchmark(
    db: Session,
    test_queries: List[str],
    top_k: int = 3,
    source_filename: Optional[str] = None,
) -> Dict[str, Any]:

    if not test_queries:
        raise ValueError("At least one benchmark query is required.")

    # Step 1: Sync PostgreSQL chunks into Milvus
    indexed_count = sync_pgvector_to_milvus(db)

    if indexed_count == 0:
        return {
            "queries_tested": 0,
            "chunks_indexed": 0,
            "pgvector_avg_latency_ms": 0.0,
            "milvus_avg_latency_ms": 0.0,
            "top1_agreement_rate": 0.0,
            "sample_comparison": [],
        }

    milvus_client = MilvusClient(uri=MILVUS_URI)

    pg_latencies: List[float] = []
    milvus_latencies: List[float] = []

    agreements = 0

    comparisons: List[Dict[str, Any]] = []

    # Step 2: Apply optional metadata filter
    filter_expr = (
        f'source_filename == "{source_filename}"'
        if source_filename
        else ""
    )

    # Step 3: Run identical queries against both databases
    for query in test_queries:

        # Benchmark PostgreSQL pgvector
        t0 = time.perf_counter()

        pg_results = rag_service.search_similar_chunks(
            db=db,
            query=query,
            top_k=top_k,
            source_filename=source_filename,
        )

        pg_ms = round(
            (time.perf_counter() - t0) * 1000,
            2,
        )

        pg_latencies.append(pg_ms)

        # Benchmark Milvus
        query_vector = rag_service.embeddings_model.embed_query(
            query
        )

        t1 = time.perf_counter()

        milvus_raw = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[query_vector],
            limit=top_k,
            filter=filter_expr,
            output_fields=[
                "source_filename",
                "chunk_index",
                "content",
            ],
        )

        milvus_ms = round(
            (time.perf_counter() - t1) * 1000,
            2,
        )

        milvus_latencies.append(milvus_ms)

        # Step 4: Compare top-1 retrieved chunk IDs
        pg_top_id = (
            pg_results[0]["id"]
            if pg_results
            else None
        )

        milvus_hits = (
            milvus_raw[0]
            if milvus_raw
            else []
        )

        milvus_top_id = (
            milvus_hits[0]["id"]
            if milvus_hits
            else None
        )

        top1_match = (
            pg_top_id is not None
            and pg_top_id == milvus_top_id
        )

        if top1_match:
            agreements += 1

        comparisons.append(
            {
                "query": query,
                "pgvector_ms": pg_ms,
                "milvus_ms": milvus_ms,
                "pgvector_top1_id": pg_top_id,
                "milvus_top1_id": milvus_top_id,
                "top1_match": top1_match,
            }
        )

    # Step 5: Calculate benchmark summary
    total = len(test_queries)

    return {
        "queries_tested": total,
        "chunks_indexed": indexed_count,
        "pgvector_avg_latency_ms": round(
            sum(pg_latencies) / total,
            2,
        ),
        "milvus_avg_latency_ms": round(
            sum(milvus_latencies) / total,
            2,
        ),
        "top1_agreement_rate": round(
            agreements / total,
            2,
        ),
        "sample_comparison": comparisons,
    }
