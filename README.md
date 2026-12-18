# DocMind · Personal RAG and OCR

Search a local collection, inspect the exact passages behind a response and correct scanned text. The Streamlit workspace is for one trusted operator. A separate FastAPI service supports isolated token-based accounts.

## Download and start

[Download DocMind ZIP](https://github.com/Hamim-Susmit/personal-rag-ocr/archive/refs/heads/main.zip) · [Docker Desktop](https://www.docker.com/products/docker-desktop/)

1. Install and start Docker Desktop with Linux containers, or Docker Engine with current Compose v2 on Linux. Extract the ZIP completely. No separate Python installation is needed.
2. Windows users double-click **Start.cmd**. On macOS or Linux open a terminal in the extracted folder and run `sh Start.command`. The first build downloads dependencies. Allow several GB of free disk space.
3. Open [DocMind on this computer](http://127.0.0.1:8501). Answer Y in the terminal to download the optional llama3 chat model. You can run Start again to install it later. First indexing attempts to download the MiniLM embedding model.
4. Open **Connected accounts**. Choose Drive or Gmail, upload your own Desktop OAuth client JSON, click **Start connection**, then **Continue to Google**. Complete consent within three minutes in the browser on this computer. Confirm your email, select a trusted folder or label and click **Import from selection**. Repeat for the second service. No account is required for local uploads.
5. Use **Stop.cmd** or `sh Stop.command` to shut down. Start again after extracting a newer ZIP. The local launcher uses the same named Docker volumes across updates, separate from the advanced setup below.

### Google setup and privacy

Each user currently needs a [Google Cloud project](https://console.cloud.google.com/) with the desired APIs enabled, an OAuth audience configured and a **Desktop app** client JSON. Add your own Google email as a test user if applicable. A web client for owner login is a different credential. Google or your organization may restrict these scopes or require renewed consent.

The signed-in connection is for imports. It does not lock the local interface. Use this launcher on a trusted, single-user computer. Anyone with local access to the app or Docker can use the connected accounts. Ports 8501 and 8765 are bound to loopback. Keep both available and use a local Docker engine. Data and reusable Google credentials persist unencrypted in separate Docker volumes. Never share the volumes. Use **Disconnect** to forget a local token and [Google permissions](https://myaccount.google.com/connections) to revoke access. Previously imported documents stay until removed. All accounts on one installation share one library.

Read-only permissions cover the whole service. Only selected direct Drive files or matching Gmail attachments are imported, up to 25 MiB each. Native Google files and nested Drive folders are skipped. Repeat the import to pick up new items. Closing the browser does not stop the containers. Do not use `down -v` unless you intend to erase the volumes.

## Alternative developer setup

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

See [advanced configuration](personal-rag/ADVANCED.md) for Google authentication, one-way imports, TrOCR, local learning, graph search, cloud answers and pgvector. This remains a local application.

## Evaluation and optional models

For an image upload, choose Build searchable PDF to export a fresh Tesseract text layer. The export uses the original image, without passage edits or masking. For optional cross-encoder reranking, point RERANKER_DIR at a trusted local single-score Sentence Transformers cross-encoder directory and select Rerank. The model is loaded per query.

Run `python -m scripts.evaluate records.jsonl` inside personal-rag to compute macro-average character and word error rates, Recall@10, MRR@10 and nDCG@10. Each line should look like the synthetic example below. Use held-out labeled records for real performance estimates.

```json
{"reference":"Invoice 58321","prediction":"Invoice 58321","relevant":["invoice"],"retrieved":["receipt","invoice"]}
```
