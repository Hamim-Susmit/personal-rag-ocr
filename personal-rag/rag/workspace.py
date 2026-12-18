"""Local library operations shared by Streamlit and FastAPI."""

from collections import Counter
from contextlib import closing
from hashlib import sha256
from time import perf_counter
from pathlib import Path
import json, re, os
from rag.core.uploads import save_upload
from rag.rag_pipeline.indexer import Indexer
from rag.rag_pipeline.hybrid import bm25, tokenize, reciprocal_rank_fusion
from rag.rag_pipeline.generator import OllamaGenerator
from rag.rag_pipeline.prompt import build_prompt
from rag.embeddings.embedder import Embedder
from rag.store.metadata_store import MetadataStore
from rag.store.vector_store import VectorStore

EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
DATE = re.compile(r"\b\d{4}-\d\d-\d\d\b")
CATEGORIES = {
    "Finance": "invoice payment receipt balance tax",
    "Employment": "salary employer employment contract",
    "Education": "university course transcript degree",
    "Health": "patient diagnosis prescription",
}


def describe(content):
    words = Counter(tokenize(content))
    scores = {k: sum(words[w] for w in v.split()) for k, v in CATEGORIES.items()}
    return dict(
        category=max(scores, key=scores.get) if any(scores.values()) else "Other",
        keywords=[w for w, n in words.most_common() if len(w) > 4][:8],
        contacts=sorted(set(EMAIL.findall(content))),
        dates=sorted(set(DATE.findall(content))),
        tasks=[
            line[:250]
            for line in content.splitlines()
            if re.search(r"\b(due|must|deadline|todo)\b", line, re.I)
        ][:25],
    )


class Library:
    def __init__(self, settings):
        self.s = settings
        settings.ensure_dirs()
        self.store = MetadataStore(settings.sqlite_path)
        self.db = self.store.conn
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS labels(doc_id TEXT PRIMARY KEY,folder TEXT,tags TEXT,note TEXT,star INTEGER);
        CREATE TABLE IF NOT EXISTS edits(chunk_id TEXT PRIMARY KEY,original TEXT);
        CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,created DEFAULT CURRENT_TIMESTAMP, question TEXT,answer TEXT,sources TEXT,elapsed REAL);
        CREATE TABLE IF NOT EXISTS events(created DEFAULT CURRENT_TIMESTAMP,action TEXT,detail TEXT);
        CREATE TABLE IF NOT EXISTS revisions(chunk_id TEXT,created DEFAULT CURRENT_TIMESTAMP,body TEXT);
        CREATE TABLE IF NOT EXISTS encoder(mode TEXT);
        """)

        days = int(os.getenv("DOCMIND_HISTORY_DAYS", "0"))
        if days > 0:
            with self.db:
                for table in ("events", "history"):
                    self.db.execute(
                        f"DELETE FROM {table} WHERE created < datetime('now',?)",
                        (f"-{days} days",),
                    )

    def close(self):
        self.store.close()

    def event(self, action, detail):
        self.db.execute(
            "INSERT INTO events(action,detail) VALUES(?,?)", (action, str(detail))
        )

    def upload(self, name, data):
        digest = sha256(data).hexdigest()
        for row in self.db.execute(
            "SELECT file_path FROM documents WHERE file_hash=?", (digest,)
        ):
            if Path(row[0]).is_file():
                raise ValueError("Already indexed")
        path = save_upload(self.s.docs_dir, name, data)
        with self.db:
            self.event("upload", path.name)
        return path.name

    def refresh(self):
        with closing(Indexer(self.s)) as idx:
            result = idx.index_path(self.s.docs_dir)
            with self.db:
                self.db.execute("DELETE FROM encoder")
                self.db.execute(
                    "INSERT INTO encoder VALUES(?)",
                    (idx.embedder._mode + self.s.embedding_model,),
                )
                self.db.execute(
                    "DELETE FROM labels WHERE doc_id NOT IN (SELECT doc_id FROM documents)"
                )
                self.db.execute(
                    "DELETE FROM edits WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)"
                )
                self.db.execute(
                    "DELETE FROM revisions WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)"
                )
                self.event("index", result)
            return result

    def catalog(self):
        return [
            dict(r)
            for r in self.db.execute("""SELECT d.doc_id,file_name,updated_at,folder,tags,note,star,
        (SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.doc_id) AS chunks
        FROM documents d LEFT JOIN labels USING(doc_id) ORDER BY updated_at DESC""")
        ]

    def preview(self, doc):
        rows = [
            dict(r)
            for r in self.db.execute(
                "SELECT chunk_id,text,locator,metadata_json FROM chunks WHERE doc_id=? ORDER BY rowid",
                (doc,),
            )
        ]
        if not rows:
            raise ValueError("Unknown document")
        return rows

    def organize(self, doc, folder, tags, note, star):
        self.preview(doc)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO labels VALUES(?,?,?,?,?)",
                (doc, folder, tags, note, int(star)),
            )
            self.event("annotate", doc)

    def correct(self, chunk, value):
        if not value.strip():
            raise ValueError("Empty correction")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO edits SELECT chunk_id,text FROM chunks WHERE chunk_id=?",
                (chunk,),
            )
            self.db.execute(
                "INSERT INTO revisions(chunk_id,body) SELECT chunk_id,text FROM chunks WHERE chunk_id=?",
                (chunk,),
            )
            if not self.db.execute(
                "UPDATE chunks SET text=? WHERE chunk_id=?", (value, chunk)
            ).rowcount:
                raise ValueError("Unknown passage")
            self.db.execute("DELETE FROM encoder")
            self.db.execute("DELETE FROM history")
            self.event("correct", chunk)
        self.refresh()

    def scan_pdf(self, doc):
        from PIL import Image
        from rag.extractors.ocr import OCRProcessor

        row = self.db.execute(
            "SELECT file_path FROM documents WHERE doc_id=?", (doc,)
        ).fetchone()
        if not row:
            raise ValueError("Unknown document")
        path = Path(row[0])
        if path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        } or not path.resolve().is_relative_to(self.s.docs_dir.resolve()):
            raise ValueError("Select a scan from this workspace")
        with Image.open(path) as image:
            return OCRProcessor(lang=self.s.ocr_lang).searchable_pdf(image)

    def remove(self, doc):
        row = self.db.execute(
            "SELECT file_path,file_hash FROM documents WHERE doc_id=?", (doc,)
        ).fetchone()
        if not row:
            raise ValueError("Unknown document")
        p = Path(row[0])
        if (
            p.parent != self.s.docs_dir.resolve()
            or not re.fullmatch("[0-9a-f]{32}_.+", p.name)
            or p.is_symlink()
            or sha256(p.read_bytes()).hexdigest() != row[1]
        ):
            raise ValueError("Only unchanged app uploads can be removed")
        p.unlink()
        with self.db:
            self.db.execute("DELETE FROM history")
            self.db.execute("DELETE FROM events WHERE detail=?", (p.name,))
            self.event("remove", doc)
        self.store.delete_document(doc)
        self.refresh()

    def search(self, q, mode="Hybrid", docs=(), k=5):
        if not q.strip():
            return [], "Empty query"
        selected = set(docs)
        corpus = {
            r[0]: r[1]
            for r in self.db.execute("SELECT chunk_id,text,doc_id FROM chunks")
            if not selected or r[2] in selected
        }
        lexical = bm25(q, corpus)
        ranked = lexical
        label = "Keyword"
        if mode != "Keyword" and corpus:
            model = Embedder(self.s.embedding_model, self.s.embedding_dim)
            saved = self.db.execute("SELECT mode FROM encoder").fetchone()
            if (
                model._mode == "model"
                and saved
                and saved[0] == "model" + self.s.embedding_model
            ):
                if os.getenv("DOCMIND_PG"):
                    from rag.postgres import search

                    matches = search(self.s, model.embed([q])[0], corpus, k * 4)
                else:
                    vs = VectorStore(self.s.index_dir, self.s.embedding_dim)
                    matches = (
                        vs.search(model.embed([q]), vs.index.ntotal)
                        if vs.index.ntotal
                        else []
                    )
                semantic = [
                    key for key, score in matches if key in corpus and score >= 0.3
                ][: k * 4]
                ranked = (
                    semantic
                    if mode == "Semantic"
                    else [
                        i for i, _ in reciprocal_rank_fusion(semantic, lexical[: k * 4])
                    ]
                )
                label = "Hybrid" if mode == "Rerank" else mode
            else:
                label = (
                    "Keyword (load the embedding model and reindex for semantic search)"
                )
        if mode == "Graph":
            from rag.intelligence import expand

            ranked = expand(ranked, corpus, k)
            label = "Graph · " + ("hybrid" if label == "Graph" else label)
        if mode == "Rerank" and ranked:
            path = os.environ.get("RERANKER_DIR")
            if not path or not Path(path).is_dir():
                raise ValueError("Set RERANKER_DIR to a local cross-encoder directory")
            from sentence_transformers import CrossEncoder

            candidates = ranked[: 4 * k]
            scores = CrossEncoder(path).predict([(q, corpus[i]) for i in candidates])
            ranked = [i for _, i in sorted(zip(scores, candidates), reverse=True)]
            label = "Cross-encoder over " + label
        return self.store.get_chunks_by_ids(ranked[:k]), label

    def ask(
        self, q, mode="Hybrid", docs=(), task="Answer", *, cloud=False, on_text=None
    ):
        start = perf_counter()
        chunks, label = self.search(q, mode, docs, self.s.top_k)
        if task != "Answer" and docs:
            ids = []
            for doc in docs:
                rows = self.preview(doc)
                if len(rows) > 12:
                    raise ValueError(
                        "Choose documents of up to 12 passages for full analysis"
                    )
                ids.extend(r["chunk_id"] for r in rows)
            chunks = self.store.get_chunks_by_ids(ids)
            label = "Selected documents"
        answer = "I don't have enough information in the indexed documents."
        if chunks:
            generator = OllamaGenerator(
                self.s.ollama_base_url,
                self.s.ollama_model,
                self.s.ollama_timeout_seconds,
            )
            prompt = build_prompt(task + " — " + q, chunks)
            if cloud:
                from rag.rag_pipeline.generator import cloud_answer

                reply = cloud_answer(prompt)
                label += " · OpenAI"
            elif on_text:
                reply = generator.stream(prompt, on_text)
            else:
                reply = generator.generate(prompt)
            cites = [int(i) for i in re.findall(r"\[(\d+)\]", reply)]
            if cites and all(1 <= i <= len(chunks) for i in cites):
                answer = reply
            elif reply.strip() != answer:
                answer = "No verifiable citation numbers. Review the passages below."
        sources = [
            dict(number=i, file=c.file_name, locator=c.locator, text=c.text)
            for i, c in enumerate(chunks, 1)
        ]
        elapsed = round(perf_counter() - start, 3)
        with self.db:
            self.db.execute(
                "INSERT INTO history(question,answer,sources,elapsed) VALUES(?,?,?,?)",
                (q, answer, json.dumps(sources), elapsed),
            )
        return dict(answer=answer, sources=sources, mode=label, seconds=elapsed)
