import io
import re
import zipfile
from xml.etree import ElementTree

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def paragraphs(data: bytes) -> list[str]:
    body = _body(data)
    result: list[str] = []
    for paragraph in body.iter(f"{{{NS['w']}}}p"):
        text = _text(paragraph)
        if text:
            result.append(text)
    return result


def table_rows(data: bytes) -> list[list[str]]:
    body = _body(data)
    rows: list[list[str]] = []
    for row in body.iter(f"{{{NS['w']}}}tr"):
        cells = [_text(cell) for cell in row.findall("w:tc", NS)]
        rows.append(cells)
    return rows


def _body(data: bytes) -> ElementTree.Element:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        xml = archive.read("word/document.xml")
    return ElementTree.fromstring(xml)


def _text(node: ElementTree.Element) -> str:
    parts = [t.text or "" for t in node.iter(f"{{{NS['w']}}}t")]
    return re.sub(r"\s+", " ", "".join(parts)).strip()
