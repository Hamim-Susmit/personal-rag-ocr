"""Local document upload storage; never overwrite existing files."""
from pathlib import Path
from uuid import uuid4

MAX_BYTES = 25 * 1024 * 1024
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".docx", ".pptx",
           ".xlsx", ".csv", ".txt", ".md", ".html", ".htm", ".epub"}


def save_upload(root: Path, name: str, data: bytes) -> Path:
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("Invalid filename")
    if Path(name).suffix.lower() not in ALLOWED:
        raise ValueError("Unsupported file extension")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("File must be between 1 byte and 25 MiB")
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{uuid4().hex}_{name}"
    with target.open("xb") as handle:
        handle.write(data)
    return target
