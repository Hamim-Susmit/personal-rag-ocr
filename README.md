# DocMind · Personal RAG and OCR

Search a local collection, inspect the exact passages behind a response and correct scanned text. The Streamlit workspace is for one trusted operator. A separate FastAPI service supports isolated token-based accounts.

## Start locally

From the repository root with Docker Compose installed, run

```sh
cd personal-rag
docker compose up --build -d
docker compose exec ollama ollama pull llama3
```

Open http://127.0.0.1:8501 and use **Library → Save and refresh index**. Try a text file containing “Invoice 58321 is due 2027-03-15.” In **Search & chat**, find 58321 or ask when invoice 58321 is due. Expand Evidence to inspect each numbered passage. Citation checks validate the number range only. Review claims against the evidence.

Keyword search works without Ollama. For semantic search set EMBEDDING_ALLOW_DOWNLOAD=1 in the Compose environment before startup and refresh the index. This allows the MiniLM model download. With no compatible model the workspace shows a keyword fallback. Hybrid search combines BM25 and cosine rankings. The 0.3 similarity cutoff is a heuristic. No accuracy or latency target is certified.

Use OCR_LANG=eng+ben or eng+spa before indexing for multilingual Tesseract. Existing unchanged files skip extraction. The confidence field averages recognized word scores. Corrections change indexed passages, leave originals intact and reset when the source changes. Export masks email addresses only. Categories, tasks, connections and ISO dates use simple rules. Selected analysis tasks accept up to three documents with twelve passages each and are subject to the model context window.

## Optional API

Install Python 3.11, Tesseract and the dependencies from personal-rag. Run the following from that directory in a private shell.

```sh
python -m pip install -r requirements.txt
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export DOCMIND_USERS="$(python -c 'import json,secrets; print(json.dumps({"owner":secrets.token_urlsafe(32)}))')"
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Use a bearer token from DOCMIND_USERS with the interactive docs at http://127.0.0.1:8000/docs. Supply a stable secret map via a local secret manager for repeat use. Each lowercase account ID has its own directory under data/accounts. Streamlit uses a separate collection. Run one API worker. Never expose either service to the public internet.

## Verification and privacy

Run `python -m pytest -q` from personal-rag. Tests generate synthetic fixtures, use real Tesseract and mock model answers. Use only trusted files. Upload limits and extension checks do not sandbox parsers. Data, annotations, chat excerpts and indexes are plaintext. Use encrypted storage. Stop services before backing up or restoring the entire data directory. Removing an unchanged app upload deletes its source and clears all chat history for that library. Manually removed files require a refresh and separate history clearing.

This is a local application. Google sync and sign-in, cloud AI, learned classification, handwriting models, advanced form extraction, graph retrieval, PostgreSQL, production access controls and managed deployment remain outside this build.

## Evaluation and optional models

For an image upload, choose Build searchable PDF to export a fresh Tesseract text layer. The export uses the original image, without passage edits or masking. For optional cross-encoder reranking, point RERANKER_DIR at a trusted local single-score Sentence Transformers cross-encoder directory and select Rerank. The model is loaded per query.

Run `python -m scripts.evaluate records.jsonl` inside personal-rag to compute macro-average character and word error rates, Recall@10, MRR@10 and nDCG@10. Each line should look like the synthetic example below. Use held-out labeled records for real performance estimates.

```json
{"reference":"Invoice 58321","prediction":"Invoice 58321","relevant":["invoice"],"retrieved":["receipt","invoice"]}
```
