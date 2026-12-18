# DocMind developer guide

[Download and run DocMind](../README.md) · [Advanced configuration](ADVANCED.md) · [Tests](tests/)

Run the commands below from `personal-rag/`. Shell examples use Bash. Stop the current installation before switching environments.

## Choose an environment

| Installation | Storage | Best suited to |
| --- | --- | --- |
| [Desktop launcher](../README.md#download-and-run) | Named Docker volumes under `docmind-local` | Personal use and browser-based Google imports |
| [Developer Compose](docker-compose.yml) | Host folder `./data` mounted at `/data` | Inspecting files and testing optional Compose profiles |
| Native Python | Relative paths under `./data` by default | Debugging, tests and model experiments |
| FastAPI | Separate directory per account under `./data/accounts` | Programmatic uploads, search and answers |

The index tracks absolute source paths. Avoid alternating between native and container paths on the same database. Preserve the entire library before migrations. Rebuilding from raw files alone loses annotations, revisions and history.

## Developer Compose

```bash
docker compose up --build -d
docker compose exec ollama ollama pull llama3
docker compose ps
docker compose logs --tail 50 rag
```

Open [Streamlit](http://127.0.0.1:8501). The developer stack publishes Ollama on loopback port 11434. Stop a host Ollama process first if it occupies that port. Use `docker compose down` to stop the stack. The desktop launcher calls its UI service `app`, keeps Ollama internal and publishes the extra Google callback port. Use that launcher for browser imports or follow the [CLI import guide](ADVANCED.md).

To enable English and Bengali OCR and allow embedding downloads, run the following before indexing.

```bash
OCR_LANG=eng+ben EMBEDDING_ALLOW_DOWNLOAD=1 docker compose up -d
```

The image includes English, Bengali and Spanish Tesseract data. Use `eng+spa` for English and Spanish. Changing languages does not reprocess unchanged files. Test new settings on a fresh library or a new sample.

## Native setup

Install Python 3.11 and Tesseract. On Ubuntu use `sudo apt-get install tesseract-ocr`. On macOS use `brew install tesseract`. On Windows install Tesseract and add its executable directory to PATH. Check language packs with `tesseract --list-langs`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OLLAMA_BASE_URL=http://127.0.0.1:11434
python -m streamlit run app/ui.py --server.address 127.0.0.1
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and set `$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"`. For chat, start [Ollama](https://ollama.com/download) on the host and run `ollama pull llama3`.

For standalone ingestion, stop other writers, place trusted documents in `data/raw_docs/` and run `python -m scripts.build_index`. Use **Save and refresh index** in the UI to record the workspace encoder and enable semantic retrieval.

## Configuration

Set variables before startup. The [Python defaults](rag/core/config.py) below can be overridden by the selected Compose file. For Docker, pass variables into the service environment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DOCS_DIR` | `data/raw_docs` | Files scanned recursively |
| `INDEX_DIR` | `data/index` | FAISS index and row mapping |
| `SQLITE_PATH` | `data/metadata.db` | Documents, labels, edits, events and conversations |
| `OCR_LANG` | `eng` | Tesseract language codes separated by `+` |
| `OCR_MIN_CHARS_THRESHOLD` | `80` | Try OCR below this native PDF character count |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Passage length and shared characters. Overlap must be smaller than length. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Text encoder |
| `EMBEDDING_DIM` | `384` | Must match encoder output |
| `EMBEDDING_ALLOW_DOWNLOAD` | `0` | Set to `1` to allow downloads. Desktop launcher enables it. |
| `TOP_K` | `5` | Retrieved passages for a normal question |
| `OLLAMA_BASE_URL` | `http://ollama:11434` | Use the loopback address for native Ollama |
| `OLLAMA_MODEL` | `llama3` | Installed generation model |
| `OLLAMA_TIMEOUT_SECONDS` | `60` | Ollama request timeout |
| `DOCMIND_HISTORY_DAYS` | `0` | Positive values prune chats and events on open |
| `DOCMIND_REQUESTS_PER_MINUTE` | `60` | Per-account API quota in one process |

For reranking, point `RERANKER_DIR` at a trusted local single-score Sentence Transformers cross-encoder directory and choose **Rerank**. See [advanced configuration](ADVANCED.md) for TrOCR, pgvector, owner login and cloud generation.

## FastAPI quickstart

Each account ID accepts 1–48 lowercase letters, digits, underscores or hyphens. Use a unique random token of at least 32 characters per account. This example generates a temporary token. Run both blocks in the same private shell.

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export DOCMIND_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DOCMIND_USERS="$(python -c 'import os,json; print(json.dumps({"owner":os.environ["DOCMIND_TOKEN"]}))')"
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1 &
API_PID=$!
```

Wait for startup, then open the [interactive API docs](http://127.0.0.1:8000/docs) or upload and search a synthetic invoice.

```bash
BASE=http://127.0.0.1:8000
AUTH="Authorization: Bearer $DOCMIND_TOKEN"
printf 'Invoice 58321 is due on March 15, 2027.\n' |
  curl -fsS -H "$AUTH" -F 'file=@-;filename=invoice.txt' "$BASE/documents"
curl -fsS -H "$AUTH" "$BASE/documents"
curl -fsS -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"question":"58321","documents":[]}' "$BASE/search"
```

Expect an upload report, a catalog with a document ID and a search response with the invoice text in `hits`. Repeating the upload can trigger duplicate detection. The document stays in the API library until deleted.

| Route | Request | Result |
| --- | --- | --- |
| `GET /documents` | Bearer token | Account catalog |
| `POST /documents` | Multipart field `file` | Filename and indexing report |
| `GET /documents/{doc}` | Document ID | Passages and locations |
| `DELETE /documents/{doc}` | Unchanged app upload ID | Removes source and clears library chat history |
| `POST /search` | JSON question and optional document IDs | Search mode and matches |
| `POST /ask` | Same JSON as search | Answer, evidence, mode and elapsed time |

Questions accept 1–2,000 characters. Supply up to 20 document IDs or omit the filter to search the account. HTTP 429 indicates the account reached its quota. Check Ollama for a 503 during generation.

Stop the example with `kill "$API_PID"` and clear the shell values with `unset AUTH DOCMIND_TOKEN DOCMIND_USERS API_PID BASE`. Load persistent credentials from a secret manager. Keep the API on loopback with a single worker because locking and quotas are process-local.

## Code map

| Path | Responsibility |
| --- | --- |
| [app/](app/) | Streamlit interface, Google account selection and REST endpoints |
| [rag/workspace.py](rag/workspace.py) | Library operations, scoped retrieval and history |
| [rag/extractors/](rag/extractors/) | File routing, native extraction and OCR |
| [rag/processing/](rag/processing/) | Passage splitting and deduplication |
| [rag/rag_pipeline/](rag/rag_pipeline/) | Indexing, ranking, prompts and generation |
| [rag/store/](rag/store/) and [rag/postgres.py](rag/postgres.py) | SQLite, FAISS and optional pgvector mirror |
| [rag/intelligence.py](rag/intelligence.py) | Classification, topic groups, entity links and handwriting |
| [scripts/google_sync.py](scripts/google_sync.py) | Incremental Google imports |

## Testing and evaluation

Run these commands in the activated environment with Tesseract installed.

```bash
python -m pytest -q
python -m scripts.smoke_test
```

The PostgreSQL test requires `TEST_PG` pointing to a disposable pgvector database. Leave it unset to skip that test. [CI](../.github/workflows/restoration-tests.yml) provisions a temporary database and exercises the Linux launcher.

To check [the evaluator](scripts/evaluate.py), save this single line as `records.jsonl`.

```json
{"reference":"Invoice 58321","prediction":"Invoice 58321","relevant":["invoice"],"retrieved":["receipt","invoice"]}
```

Run `python -m scripts.evaluate records.jsonl`. The OCR text matches exactly and the only relevant document ranks second. Expect character and word error rates of 0, Recall@10 of 1, reciprocal rank of 0.5 and nDCG@10 of about 0.631. The script averages each metric across records. This fixture checks the calculation. Use held-out examples with human labels to measure application quality.
