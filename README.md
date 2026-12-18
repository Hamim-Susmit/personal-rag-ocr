# DocMind AI — Personal RAG & OCR

Local-first document intelligence using Python, Streamlit, Tesseract, FAISS, SQLite and Ollama.

See [application setup](personal-rag/README.md).

## Development status

The existing application supports document extraction, incremental indexing and semantic retrieval. The development branch adds BM25, reciprocal rank fusion, a hybrid search selector and regression tests. These changes require CI and end-to-end validation before release.

## Privacy

This application is currently a single-user local prototype, not a secure multi-tenant service. Do not expose it publicly or upload confidential documents to the repository. Keep raw documents, indexes, credentials and model caches outside Git. Use synthetic test data. Repository privacy alone does not secure a deployed application.

## Roadmap

- [ ] Secure document uploads, metadata, tags, preview and deletion
- [ ] OCR confidence, multilingual OCR, handwriting and table extraction
- [ ] Reranking, grounded citations, abstention and retrieval benchmarks
- [ ] FastAPI, authentication, user isolation and PostgreSQL/pgvector
- [ ] Optional Google Drive and Gmail import with explicit consent
- [ ] Document classification, entity extraction and knowledge graph
- [ ] Analytics, audit logs, retention and deployment hardening
- [ ] End-to-end and security testing
