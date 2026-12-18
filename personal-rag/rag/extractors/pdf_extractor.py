from __future__ import annotations

from pathlib import Path
import fitz
from PIL import Image

from rag.core.models import Page
from rag.extractors.ocr import OCRProcessor


def extract_pdf(
    path: Path, doc_id: str, ocr: OCRProcessor, ocr_min_chars_threshold: int
) -> list[Page]:
    pages: list[Page] = []
    with fitz.open(path) as pdf:
        for idx, page in enumerate(pdf, start=1):
            native_text = page.get_text("text").strip()
            text = native_text
            used_ocr = False
            if len(native_text) < ocr_min_chars_threshold:
                pix = page.get_pixmap(
                    dpi=min(
                        240,
                        max(1, int(240000 / max(page.rect.width, page.rect.height))),
                    ),
                    colorspace=fitz.csRGB,
                )
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ocr_text = ocr.image_to_text(image)
                if ocr_text:
                    text = ocr_text
                    used_ocr = True
            fields = {
                widget.field_name: str(widget.field_value)
                for widget in page.widgets()
                if widget.field_name
            }
            if fields:
                text += "\n" + "\n".join(f"{k}: {v}" for k, v in fields.items())
            if native_text and hasattr(page, "find_tables"):
                for table in page.find_tables().tables:
                    text += "\n" + "\n".join(
                        " | ".join(cell or "" for cell in row)
                        for row in table.extract()
                    )
            pages.append(
                Page(
                    doc_id=doc_id,
                    file_path=str(path),
                    file_name=path.name,
                    page_number=idx,
                    locator=f"p.{idx}",
                    text=text,
                    extra_metadata={
                        "type": "pdf",
                        "ocr_used": used_ocr,
                        "fields": fields,
                        "confidence": ocr.confidence if used_ocr else None,
                    },
                )
            )
    return pages
