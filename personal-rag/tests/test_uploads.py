import pytest
from rag.core.uploads import save_upload


@pytest.mark.parametrize("name", ["../a.pdf", "a/b.pdf", "a\\b.pdf", "a.exe"])
def test_invalid_names(tmp_path, name):
    with pytest.raises(ValueError):
        save_upload(tmp_path, name, b"data")


def test_unique_uploads(tmp_path):
    a = save_upload(tmp_path, "note.txt", b"first")
    b = save_upload(tmp_path, "note.txt", b"second")
    assert a != b
    assert a.read_bytes() == b"first"
    assert b.read_bytes() == b"second"


def test_empty_upload(tmp_path):
    with pytest.raises(ValueError):
        save_upload(tmp_path, "note.txt", b"")
