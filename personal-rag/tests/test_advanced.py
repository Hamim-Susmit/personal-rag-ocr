import os, base64
from contextlib import closing
from unittest.mock import patch, MagicMock
import pytest, numpy as np
from rag.core.config import Settings
from rag.intelligence import classify, expand, clusters
from rag.workspace import Library
from scripts.google_sync import sync
from rag.rag_pipeline.generator import OllamaGenerator, cloud_answer


def settings(p):
    return Settings(
        docs_dir=p / "docs", sqlite_path=p / "index.db", index_dir=p / "index"
    )


def test_intelligence():
    assert (
        classify([("Travel", "plane flight"), ("Work", "salary contract")], "contract")
        == "Work"
    )
    assert len(set(clusters(["plane flight", "salary contract"], 2))) == 2
    assert expand(["a"], {"a": "PO-678", "b": "po-678", "c": "random"}, 4) == ["a", "b"]


def test_graph_scope(tmp_path):
    with closing(Library(settings(tmp_path))) as lib:
        lib.upload("a.txt", b"zebra PO-333")
        lib.upload("b.txt", b"PO-333 delivery")
        lib.refresh()
        assert len(lib.search("zebra", "Graph")[0]) == 2
        doc = next(
            r["doc_id"] for r in lib.catalog() if r["file_name"].endswith("a.txt")
        )
        assert len(lib.search("zebra", "Graph", [doc])[0]) == 1


def test_gmail(tmp_path):
    http = MagicMock()
    http.get.return_value.json.side_effect = [
        {"messages": [{"id": "one"}]},
        {
            "payload": {
                "parts": [
                    {
                        "filename": "invoice.txt",
                        "partId": "1",
                        "body": {
                            "size": 5,
                            "data": base64.urlsafe_b64encode(b"zebra").decode(),
                        },
                    }
                ]
            }
        },
    ] * 2
    with closing(Library(settings(tmp_path))) as lib:
        assert sync(lib, http, "gmail", "Label_1")["processed"] == 1
        assert sync(lib, http, "gmail", "Label_1")["processed"] == 0
        assert len(lib.catalog()) == 1


def test_drive(tmp_path):
    http = MagicMock()
    http.get.return_value.json.return_value = {
        "files": [
            {
                "name": "doc.txt",
                "id": "a",
                "size": "5",
                "version": "1",
                "mimeType": "text/plain",
            }
        ]
    }
    http.get.return_value.__enter__.return_value.iter_content.return_value = [b"zebra"]
    with closing(Library(settings(tmp_path))) as lib:
        assert sync(lib, http, "drive", "abc")["index"]["reindexed"] == 1


def test_cloud_and_stream(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with patch("requests.post") as post:
        with pytest.raises(ValueError):
            cloud_answer("x")
        post.assert_not_called()
        monkeypatch.setenv("OPENAI_API_KEY", "fake")
        monkeypatch.setenv("DOCMIND_OPENAI_MODEL", "test")
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "answer"}}]
        }
        assert cloud_answer("q") == "answer"
        post.return_value.__enter__.return_value.iter_lines.return_value = [
            b'{"response":"a"}',
            b'{"response":"b","done":true}',
        ]
        parts = []
        assert (
            OllamaGenerator("http://localhost", "test").stream("q", parts.append)
            == "ab"
        )
        assert parts == ["a", "ab"]


@pytest.mark.skipif(not os.getenv("TEST_PG"), reason="requires ephemeral PostgreSQL")
def test_pg(tmp_path, monkeypatch):
    from rag.postgres import replace, search

    monkeypatch.setenv("DOCMIND_PG", os.environ["TEST_PG"])
    a, b = settings(tmp_path / "a"), settings(tmp_path / "b")
    replace(a, ["a", "b"], np.eye(2))
    replace(b, ["c"], np.array([[1.0, 0.0]]))
    assert search(a, np.array([1.0, 0.0]), ["a", "b", "c"], 3) == [
        ("a", 1.0),
        ("b", 0.0),
    ]
    replace(a, [], [])
    assert search(a, np.array([1.0, 0.0]), ["a"], 3) == []


def test_login_gate(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DOCMIND_GOOGLE_OWNER", "owner@example.org")
    ui = AppTest.from_file(str(Path("app/ui.py").resolve())).run()
    assert not ui.exception
    assert [b.label for b in ui.button] == ["Sign in with Google"]
    assert (
        not ui.file_uploader
        if hasattr(ui, "file_uploader")
        else not ui.get("file_uploader")
    )


def test_form(tmp_path):
    import fitz
    from rag.extractors.pdf_extractor import extract_pdf
    from rag.extractors.ocr import OCRProcessor

    with fitz.open() as pdf:
        page = pdf.new_page()
        widget = fitz.Widget()
        widget.field_name = "Contract"
        widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
        widget.field_value = "AGR-993"
        widget.rect = fitz.Rect(10, 10, 200, 40)
        page.add_widget(widget)
        pdf.save(tmp_path / "form.pdf")
    p = extract_pdf(tmp_path / "form.pdf", "test", OCRProcessor(), 0)[0]
    assert p.extra_metadata["fields"]["Contract"] == "AGR-993"


def test_quota(monkeypatch):
    from app.api import check_quota
    from fastapi import HTTPException

    monkeypatch.setenv("DOCMIND_REQUESTS_PER_MINUTE", "1")
    check_quota("limited")
    with pytest.raises(HTTPException) as exc:
        check_quota("limited")
    assert exc.value.status_code == 429
    check_quota("separate")


def test_retention(tmp_path, monkeypatch):
    s = settings(tmp_path)
    with closing(Library(s)) as lib:
        with lib.db:
            lib.db.execute(
                "INSERT INTO history(created,question) VALUES('2001-01-01','old')"
            )
        lib.upload("x.txt", b"first")
        lib.refresh()
        doc = lib.catalog()[0]["doc_id"]
        chunk = lib.preview(doc)[0]["chunk_id"]
        lib.correct(chunk, "second")
        lib.correct(chunk, "third")
        assert [
            r[0] for r in lib.db.execute("SELECT body FROM revisions ORDER BY rowid")
        ] == ["first", "second"]
        with lib.db:
            lib.db.execute(
                "INSERT INTO history(created,question) VALUES('2001-01-01','old')"
            )
    monkeypatch.setenv("DOCMIND_HISTORY_DAYS", "7")
    with closing(Library(s)) as lib:
        assert not lib.db.execute("SELECT * FROM history").fetchall()
        lib.remove(doc)
        assert not lib.db.execute("SELECT * FROM revisions").fetchall()


def test_owner_profile_fails_closed(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DOCMIND_REQUIRE_LOGIN", "1")
    monkeypatch.delenv("DOCMIND_GOOGLE_OWNER", raising=False)
    ui = AppTest.from_file(str(Path("app/ui.py").resolve())).run()
    assert not ui.exception and ui.error
    assert not ui.get("file_uploader")
