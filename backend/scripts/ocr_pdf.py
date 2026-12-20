"""One-time OCR for scanned PDFs. Writes a sidecar JSON next to the PDF.

    cd backend && python -m scripts.ocr_pdf data/raw/refunds/some_scan.pdf

The sidecar is committed with the PDF, so index builds (e.g. on Render) need no OCR tooling.
Requires the `tesseract` binary (with eng + hin data) and `pytesseract` + `Pillow`.
OCR can misread digits, so numbers (fees, hours, percentages) in OCR'd documents must be
spot-checked against the page images before the document is marked current_verified.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import pymupdf

SIDECAR_SUFFIX = ".ocr.json"


def sidecar_path(pdf: Path) -> Path:
    return pdf.with_suffix(pdf.suffix + SIDECAR_SUFFIX)


def ocr_pdf(pdf: Path, dpi: int = 250, lang: str = "eng+hin") -> dict:
    import pytesseract
    from PIL import Image

    pages = []
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc, start=1):
            img = Image.open(io.BytesIO(page.get_pixmap(dpi=dpi).tobytes("png"))).convert("L")
            data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
            confs = [float(c) for c, w in zip(data["conf"], data["text"]) if w.strip() and float(c) >= 0]
            pages.append({
                "page": i,
                "text": pytesseract.image_to_string(img, lang=lang),
                "mean_confidence": round(sum(confs) / max(len(confs), 1), 1),
                "words": len(confs),
            })
            print(f"  page {i}/{len(doc)} conf={pages[-1]['mean_confidence']}", file=sys.stderr)
    return {"source_file": pdf.name, "engine": "tesseract", "lang": lang, "dpi": dpi, "pages": pages}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--dpi", type=int, default=250)
    ap.add_argument("--lang", default="eng+hin")
    a = ap.parse_args()
    result = ocr_pdf(a.pdf, a.dpi, a.lang)
    out = sidecar_path(a.pdf)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
