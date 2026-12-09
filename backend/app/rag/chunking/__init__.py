"""Structure-aware knowledge chunking pipeline for ROADGUARD RAG (B8)."""

from .chunker import (
    ChunkingConfig,
    DEFAULT_CHUNKS_DIR,
    TextChunk,
    chunk_all_processed_documents,
    chunk_extracted_document,
    load_chunks,
)

__all__ = [
    "ChunkingConfig",
    "DEFAULT_CHUNKS_DIR",
    "TextChunk",
    "chunk_all_processed_documents",
    "chunk_extracted_document",
    "load_chunks",
]
