"""Optional localhost API. Tokens are provisioned outside the repository."""

import os, json, secrets, re
from pathlib import Path
from contextlib import closing
from threading import Lock
from fastapi import FastAPI, Depends, HTTPException, UploadFile
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from rag.core.config import Settings
from rag.core.uploads import MAX_BYTES
from rag.workspace import Library

app = FastAPI(title="DocMind")
lock = Lock()
from collections import defaultdict, deque
from time import monotonic

requests_by_user = defaultdict(deque)
quota_lock = Lock()


def check_quota(user):
    with quota_lock:
        now = monotonic()
        calls = requests_by_user[user]
        while calls and calls[0] <= now - 60:
            calls.popleft()
        if len(calls) >= int(os.getenv("DOCMIND_REQUESTS_PER_MINUTE", "60")):
            raise HTTPException(
                429, "Request limit reached", headers={"Retry-After": "60"}
            )
        calls.append(now)


def account(auth: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    for user, key in json.loads(os.getenv("DOCMIND_USERS", "{}")).items():
        if (
            re.fullmatch("[a-z0-9_-]{1,48}", user)
            and len(key) >= 32
            and secrets.compare_digest(key.encode(), auth.credentials.encode())
        ):
            check_quota(user)
            root = Path(os.getenv("DOCMIND_HOME", "data/accounts")) / user
            return Settings(
                docs_dir=root / "docs",
                index_dir=root / "index",
                sqlite_path=root / "library.db",
            )
    raise HTTPException(401, "Invalid token")


def run(settings, fn):
    try:
        with lock, closing(Library(settings)) as lib:
            return fn(lib)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(503, "Local service unavailable") from e


@app.get("/documents")
def documents(s=Depends(account)):
    return run(s, lambda lib: lib.catalog())


@app.post("/documents")
def upload(file: UploadFile, s=Depends(account)):
    def ingest(lib):
        name = lib.upload(file.filename, file.file.read(MAX_BYTES + 1))
        return dict(file=name, index=lib.refresh())

    return run(s, ingest)


@app.get("/documents/{doc}")
def preview(doc: str, s=Depends(account)):
    return run(s, lambda lib: lib.preview(doc))


@app.delete("/documents/{doc}")
def remove(doc: str, s=Depends(account)):
    return run(s, lambda lib: lib.remove(doc))


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    documents: list[str] = Field(default_factory=list, max_length=20)


@app.post("/search")
def search(q: Query, s=Depends(account)):
    def find(lib):
        hits, mode = lib.search(q.question, docs=q.documents)
        return dict(
            mode=mode,
            hits=[dict(file=c.file_name, locator=c.locator, text=c.text) for c in hits],
        )

    return run(s, find)


@app.post("/ask")
def ask(q: Query, s=Depends(account)):
    return run(s, lambda lib: lib.ask(q.question, docs=q.documents))
