from pathlib import Path
from contextlib import closing
from unittest.mock import patch
import json
import pytest
import fitz
from fastapi.testclient import TestClient
from app.api import app
from rag.core.config import Settings
from rag.workspace import Library, describe


@pytest.fixture
def settings(tmp_path):
    return Settings(
        docs_dir=tmp_path / "docs",
        index_dir=tmp_path / "index",
        sqlite_path=tmp_path / "data.db",
    )


def test_lifecycle(settings):
    with closing(Library(settings)) as lib:
        data = b"Invoice due 2026-01-03 team@example.org"
        lib.upload("test.csv", data)
        lib.upload("second.txt", b"Oranges")
        assert lib.refresh()["reindexed"] == 2
        with pytest.raises(ValueError):
            lib.upload("dup.csv", data)
        a, b = sorted(lib.catalog(), key=lambda d: d["file_name"][-3:])
        doc = a["doc_id"]
        assert not lib.search("invoice", docs=[b["doc_id"]])[0]
        lib.organize(doc, "Office", "urgent", "note", True)
        assert any(d["star"] for d in lib.catalog())
        assert describe(data.decode())["dates"] == ["2026-01-03"]
        with patch(
            "rag.workspace.OllamaGenerator.generate", return_value="January 3 [1]"
        ):
            assert lib.ask("invoice")["sources"][0]["text"] == data.decode()
        with patch("rag.workspace.OllamaGenerator.generate", return_value="False [99]"):
            assert "False" not in lib.ask("invoice")["answer"]
        lib.correct(lib.preview(doc)[0]["chunk_id"], "Replacement")
        assert lib.search("Replacement")[0]
        lib.remove(doc)
        assert not lib.search("Replacement")[0]
        assert not lib.db.execute("SELECT * FROM history").fetchall()


def test_scan(settings):
    with fitz.open() as pdf:
        page = pdf.new_page(width=480, height=130)
        page.insert_text((30, 60), "Invoice number 58321", fontsize=28)
        png = page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes()
    with closing(Library(settings)) as lib:
        lib.upload("scan.png", png)
        assert lib.refresh()["reindexed"] == 1
        assert lib.search("58321")[0]
        with fitz.open(
            stream=lib.scan_pdf(lib.catalog()[0]["doc_id"]), filetype="pdf"
        ) as out:
            assert "58321" in out[0].get_text()
        r = lib.preview(lib.catalog()[0]["doc_id"])[0]
        assert json.loads(r["metadata_json"])["confidence"] > 0


def test_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCMIND_HOME", str(tmp_path))
    monkeypatch.setenv("DOCMIND_USERS", json.dumps({"one": "a" * 40, "two": "b" * 40}))
    c = TestClient(app)
    assert c.get("/documents").status_code in (401, 403)
    c.headers["Authorization"] = "Bearer " + "a" * 40
    assert (
        c.post("/documents", files={"file": ("x.txt", b"zebra")}).json()["index"][
            "reindexed"
        ]
        == 1
    )
    doc = c.get("/documents").json()[0]["doc_id"]
    assert c.post("/search", json={"question": "zebra"}).json()["hits"]
    c.headers["Authorization"] = "Bearer " + "b" * 40
    assert c.get("/documents").json() == []
    assert c.get("/documents/" + doc).status_code == 400
    assert c.delete("/documents/" + doc).status_code == 400
    assert not c.post("/search", json={"question": "zebra"}).json()["hits"]


def test_ui(settings, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("rag.core.config.get_settings", lambda: settings)
    with closing(Library(settings)) as lib:
        lib.upload("sample.txt", b"Invoice due 2026-01-03")
        lib.refresh()
    ui = AppTest.from_file(str(Path("app/ui.py").resolve()), default_timeout=20).run()
    assert not ui.exception
    for page in ["Search & chat", "Connections", "Activity", "Intelligence"]:
        ui.sidebar.radio[0].set_value(page).run()
        assert not ui.exception


def test_metrics():
    from scripts.evaluate import score

    metrics = score(
        dict(reference="abc", prediction="ab", relevant=["b"], retrieved=["a", "b"])
    )
    assert metrics["cer"] == pytest.approx(1 / 3)
    assert metrics["wer"] == metrics["recall"] == 1
    assert metrics["reciprocal_rank"] == 0.5
    assert 0 < metrics["ndcg"] < 1


def test_office_and_mixed_pdf(settings):
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation

    with closing(Library(settings)) as l:
        d = settings.docs_dir
        doc = Document()
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Orchid"
        doc.save(d / "sample.docx")
        wb = Workbook()
        wb.active["A1"] = "Orchid"
        wb.save(d / "sample.xlsx")
        pp = Presentation()
        pp.slides.add_slide(pp.slide_layouts[0]).shapes.title.text = "Orchid"
        pp.save(d / "sample.pptx")
        (d / "sample.html").write_text("<p>Orchid</p>")
        with fitz.open() as pdf:
            page = pdf.new_page()
            page.insert_text((30, 55), "Orchid " * 14)
            img = page.get_pixmap().tobytes()
            pdf.new_page().insert_image(fitz.Rect(0, 0, 595, 842), stream=img)
            pdf.save(d / "mixed.pdf")
        assert l.refresh()["reindexed"] == 5
        hits = l.search("Orchid", "Keyword", k=10)[0]
        assert len(hits) == 6
        assert {c.locator for c in hits if c.file_name == "mixed.pdf"} == {"p.1", "p.2"}
