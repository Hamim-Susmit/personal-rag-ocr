# DocMind · Personal RAG & OCR

Search your own documents, ask questions about scanned pages, and check answers against the original passages. DocMind runs on your computer. You can start with a local file, then optionally import from Google Drive or Gmail.

**[Download the ZIP](https://github.com/Hamim-Susmit/personal-rag-ocr/archive/refs/heads/main.zip)** · [Connect Google](#connect-google-drive-or-gmail) · [Troubleshooting](#troubleshooting) · [Developer guide](personal-rag/README.md) · [Advanced features](personal-rag/ADVANCED.md)

> **Before you import personal files**  
> The downloadable edition is for one trusted user. Its Google connection authorizes imports. Anyone who can open the running app can see the same library and use its connections. Keep the app on your own computer and protect the disk and Docker account.

## Download and run

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) with Linux containers, or use Docker Engine with a current Compose v2 on Linux. Start Docker, download the ZIP, and **extract the entire folder**. The launcher installs Python, OCR and the app inside containers.

| System | Start | Stop |
| --- | --- | --- |
| Windows | Double-click [Start.cmd](Start.cmd) | Double-click [Stop.cmd](Stop.cmd) |
| macOS | In Terminal, run `sh Start.command` | Run `sh Stop.command` |
| Linux | In a terminal, run `sh Start.command` | Run `sh Stop.command` |

Run these commands from the extracted folder containing the start and stop scripts. Leave the terminal open during the first build. You need internet access and several GB of free space for downloads.

1. Wait for the browser to open. You can also visit [DocMind at 127.0.0.1:8501](http://127.0.0.1:8501).
2. At the terminal prompt, choose **Y** for local AI chat with Llama 3 or **N** to start with OCR and search. The optional model takes several additional GB. Run the launcher again to download it later.
3. Open **Library** and try the example below. Google sign-in is optional.
4. When finished, run the stop script. Closing the browser leaves the containers running.

### Try it with one document

Create a plain text file named `invoice.txt` containing the following fictional example.

> Invoice 58321 is due on March 15, 2027. The balance is $240.

1. Under **Library**, upload the file and select **Save and refresh index**. Look for one reindexed file and zero failures. Uploading the same file again may instead report a duplicate.
2. Open **Search & chat**, choose **Keyword**, enter `58321`, and select **Find passages**. The invoice text should appear even without the chat model.
3. If you downloaded Llama 3, choose **Answer**, ask “When is invoice 58321 due?” and select **Ask Ollama**. Check the date against the numbered passage under **Evidence**.

The app checks that citation numbers exist. It cannot guarantee that the cited passage supports every claim. Check the evidence before relying on an answer.

## Connect Google Drive or Gmail

Each installation currently needs a **Google Desktop OAuth client JSON**. The download contains no shared Google credentials. If you only need local search, skip this section.

### One-time setup

1. Open [Google Cloud Console](https://console.cloud.google.com/) and select or create a project.
2. Enable [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com), [Gmail API](https://console.cloud.google.com/apis/library/gmail.googleapis.com), or both.
3. Configure the Google Auth Platform audience and consent screen. If the app is in testing mode, add the Google account you plan to use as a test user.
4. Under [Clients](https://console.cloud.google.com/auth/clients), create a **Desktop app** client and download its JSON file. Keep the file private and outside the extracted project. The optional owner sign-in feature uses a separate web client.

### Connect and import

1. In **Connected accounts**, choose **Google Drive** or **Gmail**.
2. Select your Desktop client JSON, click **Start connection**, then **Continue to Google**.
3. Complete consent within three minutes in a browser on the computer running Docker. Check the email displayed when you return to DocMind.
4. Select a trusted folder or label. Click **Import from selection** and check the indexing report. Repeat for the other service if needed.

| Source | What the importer reads | What to expect on another import |
| --- | --- | --- |
| Drive | Supported files directly inside the selected folder | New versions can appear as separate uploads. Subfolders and Google-native Docs, Sheets and Slides are skipped. |
| Gmail | Supported attachments on messages matching the selected label | Previously processed attachments are skipped. Email body text is not indexed. |

Google grants read-only access across the selected service. The folder or label filters what DocMind imports. Start with a small selection, especially for Gmail. Export Google-native documents as PDF or Office files to include them.

**Refresh manually** by repeating the import. Remote deletion does not remove local copies. **Disconnect** removes the saved token for that service. To withdraw the Google grant, visit [Google account connections](https://myaccount.google.com/connections). Delete imported documents separately if you no longer want them in the library.

## What you can do

| Workspace | Main actions |
| --- | --- |
| Library | Upload files, inspect OCR confidence, correct passages, review revisions, assign folders, add tags and notes, bookmark and export. |
| Search & chat | Find passages, ask questions, compare documents, summarize, translate, extract deadlines or fields, and generate study questions. |
| Connections | Browse dates and see documents with shared contacts or keywords. |
| Activity | Review document and passage counts, saved answers, response times and recent events. |
| Intelligence | Cluster documents by topic, suggest folders from your examples, or transcribe a cropped handwritten line with a configured TrOCR model. |
| Connected accounts | Connect Google accounts, select sources, import and disconnect. |

### Supported files and limits

- **Documents** — PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown, HTML, HTM and EPUB.
- **Images** — PNG, JPG, JPEG and WebP. The upload and Google import limit is **25 MiB per file**. Use only trusted files. File checks do not isolate document parsers.
- **Scans** — PDF extraction first reads the text layer. Pages with little text go through Tesseract. OCR confidence is an average of word scores, not measured accuracy.
- **Corrections** — Saving a correction changes the indexed passage and retains earlier versions. The original file stays unchanged. Source re-extraction replaces passage edits. A searchable PDF generated from an image uses the original scan.
- **Analysis** — Select up to three documents for full-document tasks, with up to twelve passages per document. The model context window can impose a smaller limit.

### Choose a search mode

| Mode | Use it for | How it works |
| --- | --- | --- |
| Keyword | Invoice numbers, names, exact terms | BM25 ranks matching words. |
| Semantic | Similar wording and paraphrases | MiniLM encodes the question and documents. FAISS compares normalized vectors. |
| Hybrid | A question with both concepts and identifiers | Reciprocal rank fusion combines keyword and semantic results. |
| Graph | Following a shared email or reference such as INV-123 | Adds related passages one link away within the selected scope. |
| Rerank | Reordering a shortlist for relevance | Requires a separate local cross-encoder. See [advanced setup](personal-rag/ADVANCED.md). |

The launcher attempts to download MiniLM on first use. If the encoder is unavailable, the workspace reports a keyword fallback. Refresh the index after installing or changing the model. **Find passages** retrieves evidence without generating an answer.

## How the system works

Optical character recognition (OCR) converts scans to text. Retrieval-augmented generation (RAG) retrieves relevant passages and includes them in the model request so you can inspect the evidence.

```mermaid
flowchart TD
    A["Local uploads"] --> C["Extract text and OCR scans"]
    B["Selected Google imports"] --> C
    C --> D["Split into passages with source locations"]
    D --> E["SQLite text and metadata"]
    D --> F["FAISS vector index"]
    E --> G["Retrieve and rank passages"]
    F --> G
    G --> H["Inspect matches"]
    G --> I["Ask the local Ollama model"]
    I --> J["Review answer and numbered evidence"]
```

The default launcher uses local inference. Setup, model downloads and Google imports require network access. The optional OpenAI configuration sends questions, filenames and retrieved text to the cloud when selected. See [advanced configuration](personal-rag/ADVANCED.md) for this option, Google owner login, pgvector and private hosting.

## Storage, updates and privacy

The [download configuration](personal-rag/compose.local.yml) uses the Docker project `docmind-local`. All connected accounts in that installation share one library.

| Docker volume | Contents |
| --- | --- |
| `docmind-local_library` | Documents, SQLite metadata, chat excerpts, corrections and search indexes |
| `docmind-local_accounts` | Reusable Google credentials |
| `docmind-local_embeddings` | Downloaded embedding model cache |
| `docmind-local_llm` | Ollama model files |

**To update**, stop the current version, back up the library volume using your Docker volume tools, extract the newer ZIP and start it with the same Docker engine. The launcher reuses the named volumes. Copying the source folder alone does not back up the library.

- The app does not encrypt these volumes. Use disk encryption and keep backups private. Avoid sharing the accounts volume.
- The stop scripts preserve data. Avoid `docker compose down -v` and volume cleanup unless you intend to erase stored data.
- Saving a correction or confirming deletion clears saved chats for the library. Removing an unchanged app upload also removes its local source file.
- The masked text export covers email addresses only. Review it for other sensitive information before sharing.

## Troubleshooting

Run these diagnostic commands from the extracted root folder.

```sh
docker info
docker compose version
docker compose -f personal-rag/compose.local.yml ps
docker compose -f personal-rag/compose.local.yml logs --tail 60 app
docker compose -f personal-rag/compose.local.yml exec ollama ollama list
```

Logs can include filenames and local paths. Remove sensitive details before sharing them.

| Symptom | What to check |
| --- | --- |
| Start script exits immediately | Start Docker, verify Linux containers are enabled and extract the whole ZIP before running the script. |
| Browser cannot reach DocMind | Wait for the app health check. Check for another process using port 8501 or 8765. Stop any other DocMind setup first. |
| Google rejects the client file | Use a Desktop client JSON. Check API enablement, the test-user list and organization restrictions. |
| Google consent succeeds but the connection times out | Use a browser on the Docker host. Confirm port 8765 is free, then restart the connection. |
| Import finds no new files | Check the account, selection, file types, size and prior imports. For Drive, check the direct folder contents. |
| Search works but chat fails | Verify `llama3` appears in the model list. Restart the launcher and choose Y to download it. |
| Scan text is poor | Try a sharper, upright scan. Check the preview and correct the passage. See the [developer guide](personal-rag/README.md) for language settings. |
| Library appears empty after an update | Check the Docker engine and launch method. The developer Compose setup and API use different storage. |

## Developers and verification

See the [developer guide](personal-rag/README.md) for native installation, the REST API, project structure, regression tests and evaluation metrics.

[GitHub Actions](https://github.com/Hamim-Susmit/personal-rag-ocr/actions/workflows/restoration-tests.yml) runs automated tests and a clean Linux Docker startup check. Tests use generated documents and real Tesseract. Simulated provider responses exercise the integration logic without accessing personal accounts. Live Google consent, model quality and native Windows or macOS startup require separate checks.
