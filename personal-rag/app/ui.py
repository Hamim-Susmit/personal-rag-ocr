from __future__ import annotations

from pathlib import Path
import streamlit as st

from rag.core.config import get_settings
from rag.core.uploads import save_upload, ALLOWED
from rag.embeddings.embedder import Embedder
from rag.rag_pipeline.generator import OllamaGenerator
from rag.rag_pipeline.indexer import Indexer
from rag.rag_pipeline.prompt import build_prompt
from rag.rag_pipeline.retriever import Retriever
from rag.store.metadata_store import MetadataStore
from rag.store.vector_store import VectorStore


st.set_page_config(page_title="Personal RAG OCR", layout="wide")
settings = get_settings()

st.title("Personal Document RAG (OCR-First)")
library_tab, index_tab, chat_tab = st.tabs(["Library", "Index", "Chat"])

with library_tab:
    st.caption("Local single-user storage. Refresh the index after uploading.")
    uploads = st.file_uploader("Add documents", type=sorted(s[1:] for s in ALLOWED), accept_multiple_files=True)
    if st.button("Save uploads"):
        for upload in uploads:
            try:
                save_upload(settings.docs_dir, upload.name, upload.getvalue())
                st.success(f"Saved {upload.name}")
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    store = MetadataStore(settings.sqlite_path)
    try:
        rows = store.conn.execute("SELECT file_name, updated_at FROM documents ORDER BY updated_at DESC").fetchall()
    finally:
        store.close()
    st.dataframe([dict(row) for row in rows])

with index_tab:
    st.subheader("Build / refresh index")
    path_str = st.text_input("Document folder", str(settings.docs_dir))
    status = st.empty()
    progress = st.progress(0)
    if st.button("Index"):
        root = Path(path_str)
        if not root.exists() or not root.is_dir():
            st.error("Document folder does not exist or is not a directory.")
        else:
            idx = Indexer(settings)

            def on_progress(current: int, total: int, msg: str) -> None:
                progress.progress(current / max(total, 1))
                status.info(msg)

            summary = idx.index_path(root, progress_cb=on_progress)
            idx.close()
            st.success(
                "Done. "
                f"Total={summary['total']} Reindexed={summary['reindexed']} Skipped={summary['skipped']} "
                f"Deleted={summary['deleted']} Failed={summary['failed']}"
            )

with chat_tab:
    st.subheader("Ask questions")
    question = st.text_area("Question")
    mode = st.radio("Retrieval mode", ["Hybrid", "Semantic"], horizontal=True)
    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            embedder = Embedder(settings.embedding_model, dim=settings.embedding_dim)
            metadata_store = MetadataStore(settings.sqlite_path)
            vector_store = VectorStore(settings.index_dir, dim=settings.embedding_dim)
            retriever = Retriever(embedder, vector_store, metadata_store)
            chunks = (retriever.retrieve_hybrid(question, settings.top_k)
                      if mode == "Hybrid" else retriever.retrieve(question, settings.top_k))
            if not chunks:
                answer = "I don’t have enough information in the indexed documents."
            else:
                prompt = build_prompt(question, chunks)
                generator = OllamaGenerator(settings.ollama_base_url, settings.ollama_model, settings.ollama_timeout_seconds)
                try:
                    answer = generator.generate(prompt)
                except RuntimeError as exc:
                    answer = f"Error: {exc}"
            st.markdown(answer)
            st.markdown("### Sources")
            if not chunks:
                st.write("- None")
            else:
                seen = set()
                for chunk in chunks:
                    key = (chunk.file_name, chunk.locator)
                    if key in seen:
                        continue
                    seen.add(key)
                    st.write(f"- [{chunks.index(chunk) + 1}] {chunk.file_name} ({chunk.locator})")
            metadata_store.close()
