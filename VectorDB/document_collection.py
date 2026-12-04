import re
from pathlib import Path
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent

DOCS_DIR = BASE_DIR / "documents" / "raw"
OUT_DIR = BASE_DIR / "documents" / "cleaned"

# When a line starts with one of these, everything after it is website junk
CUTOFF_STARTS = (
    "related resources",
    "related articles",
    "learn more",
    "explore more",
    "recommended resources",
    "get started",
    "products",
    "solutions",
    "company",
)


def extract_text(pdf_path):
    """Read all pages of a PDF and return the text as one string."""
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def clean_text(text):
    """Remove page numbers, breadcrumbs, repeated lines and footer junk."""
    lines = []
    seen = set()
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line.strip())

        # stop at the footer / related links part of the web page
        if line.lower().startswith(CUTOFF_STARTS):
            break

        # skip page numbers
        if re.fullmatch(r"\d{1,3}", line):
            continue

        # skip breadcrumb lines like "Learning Center / DNS"
        if line.count(" / ") >= 1 and len(line) < 80:
            continue

        # skip exact repeated lines (but keep blank lines)
        if line and line in seen:
            continue
        seen.add(line)

        lines.append(line)

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)   # many blank lines -> one
    return text.strip()


def main():
    for pdf_path in DOCS_DIR.glob("*/*.pdf"):
        topic = pdf_path.parent.name
        if topic == "cleaned":
            continue
        print(f"Reading {topic}/{pdf_path.name}")
        text = clean_text(extract_text(pdf_path))

        out_folder = OUT_DIR / topic
        out_folder.mkdir(parents=True, exist_ok=True)
        out_file = out_folder / (pdf_path.stem + ".txt")
        out_file.write_text(text, encoding="utf-8")
        print(f"  saved {out_file} ({len(text)} characters)")


if __name__== "__main__":
    main()