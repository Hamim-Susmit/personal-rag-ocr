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
