import io
import zipfile

from app.adapter.casefiles.docx_text import paragraphs, table_rows


def document_text(data: bytes) -> str:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return data.decode("utf-8-sig")
    lines = paragraphs(data)
    lines.extend(" | ".join(cell for cell in row if cell) for row in table_rows(data))
    return "\n".join(line for line in lines if line)
