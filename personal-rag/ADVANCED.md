# Advanced features

Run commands from personal-rag. Use Python 3.11 with requirements.txt installed. The default setup runs locally without an external account. For native operation set OLLAMA_BASE_URL=http://127.0.0.1:11434 and run `python -m streamlit run app/ui.py --server.address 127.0.0.1`. Environment settings below are for that process. Keep credentials and model directories outside the repository.

## Google owner access

Create a Google OAuth web client for the redirect URI below. Create a local .streamlit/secrets.toml with the following content, substituting private values. Set DOCMIND_GOOGLE_OWNER to the single allowed email address before starting Streamlit. Without it the UI remains open to local users. This gate does not change FastAPI bearer authentication.

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "replace-with-a-long-random-secret"
client_id = "your-web-client-id"
client_secret = "your-web-client-secret"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

## Google imports

Use a separate desktop OAuth client and enable the corresponding API. Run on a host with a browser, with other writers stopped. Store tokens outside Git in a private directory. The CLI requests read-only account scopes. Its filters limit the import, not the scope of Google permissions. Only select folders or labels containing trusted files.

```sh
mkdir -p -m 700 ~/.docmind
python -m scripts.google_sync drive FOLDER_ID --client ~/.docmind/client.json --token ~/.docmind/drive.json
python -m scripts.google_sync gmail LABEL_ID --client ~/.docmind/client.json --token ~/.docmind/gmail.json
```

Rerun to import new files or attachments. Drive revisions are separate uploads. Native Google documents and subfolders are skipped. Remote deletions never remove local copies. Revoking Google access and removing the local token stops future imports. No background polling runs by default.

## Intelligence and answers

- Assign at least two different folders and select Intelligence to predict folders for unlabeled files with multinomial naive Bayes. TF-IDF and K-means group similar files. No labels are automatically changed.
- Graph mode follows one hop through shared email addresses or references such as INV-123. Only selected passages can participate. The resulting evidence feeds the citation pipeline.
- Set TROCR_DIR to a trusted local TrOCR model directory containing processor files and safetensors weights. Upload a single cropped handwritten line under Intelligence. Review the draft before indexing. Digital PDF forms and detected tables are included during extraction. Refreshing unchanged files skips re-extraction.
- The UI streams draft Ollama text before citation checks. Set OPENAI_API_KEY and DOCMIND_OPENAI_MODEL for optional Chat Completions. Each checked cloud request sends the question and unmasked evidence to OpenAI. Costs and provider retention policies apply.

## PostgreSQL

For a local Docker installation use a fresh random hexadecimal POSTGRES_PASSWORD and run

```sh
docker compose -f docker-compose.yml -f compose.pg.yml up --build -d
docker compose exec ollama ollama pull llama3
```

Alternatively set DOCMIND_PG to a dedicated PostgreSQL connection URI with pgvector installed. Refresh the library after enabling the mirror or changing the encoder. Embeddings are mirrored into PostgreSQL. SQLite remains authoritative for documents and labels. Semantic retrieval requires the configured embedding model. Set EMBEDDING_ALLOW_DOWNLOAD=1 for the initial download. Use distinct databases for independent hosts. The mirror uses the resolved SQLite path as workspace identity. Back up and protect both stores. Do not expose this development database or single-user UI on public networks.

## Verification

Run `python -m pytest -q`. TEST_PG enables integration tests against a disposable pgvector database. The tests use simulated Google and generation services, with no live credentials. They do not measure handwriting accuracy, model quality or production readiness.

## Local controls

Set DOCMIND_REQUESTS_PER_MINUTE for the per-account FastAPI sliding window (default 60 in one process). Set DOCMIND_HISTORY_DAYS to a positive integer to prune old chat and event records on workspace open. Zero retains them until cleared. Passage correction versions are displayed beside the original. Re-extracting or deleting a document removes its indexed passage history on refresh.

## Private host deployment

The optional owner profile keeps the existing loopback binding. Set DOCMIND_GOOGLE_OWNER and DOCMIND_SECRETS (an absolute path to the configured secrets.toml). Place optional local models in models/trocr and models/reranker. Run `docker compose -f docker-compose.yml -f compose.owner.yml up --build -d`. Add `-f compose.pg.yml` before `up` to add pgvector. Use a private SSH tunnel to the host's loopback port 8501 and the registered localhost redirect. The profile requires login, defaults to 30-day chat and event retention and mounts the secrets file read-only. Verify the signed-out screen before adding documents. This configuration does not provision a cloud account, DNS or a public endpoint.
