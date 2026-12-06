"""Small, valid Office and PDF documents for the fictional corpus and demo."""
import re
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

PACKAGE = "http://schemas.openxmlformats.org/package/2006"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
CONTENT = "application/vnd.openxmlformats-officedocument"


def relationship(kind, target):
    return (f'<Relationships xmlns="{PACKAGE}/relationships">'
            f'<Relationship Id="rId1" Type="{OFFICE}/{kind}" Target="{target}"/></Relationships>')


def write_office(path, text):
    if path.suffix == ".docx":
        main = "word/document.xml"
        parts = {main: (f'<w:document xmlns:w="{WORD}"><w:body>' +
                        "".join(f'<w:p><w:r><w:t xml:space="preserve">{escape(line)}</w:t></w:r></w:p>'
                                for line in text.splitlines()) + '</w:body></w:document>')}
        types = {main: f"{CONTENT}.wordprocessingml.document.main+xml"}
    else:
        main, sheet = "xl/workbook.xml", "xl/worksheets/sheet1.xml"
        # Demo and corpus tables use short ASCII column names and string cells.
        import csv
        rows = []
        for row_number, values in enumerate(csv.reader(text.splitlines()), 1):
            cells = "".join(f'<c r="{chr(65 + col)}{row_number}" t="inlineStr">'
                            f'<is><t xml:space="preserve">{escape(value)}</t></is></c>'
                            for col, value in enumerate(values))
            rows.append(f'<row r="{row_number}">{cells}</row>')
        parts = {
            main: (f'<workbook xmlns="{SHEET}" xmlns:r="{OFFICE}"><sheets>'
                   '<sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'),
            sheet: f'<worksheet xmlns="{SHEET}"><sheetData>{"".join(rows)}</sheetData></worksheet>',
            "xl/_rels/workbook.xml.rels": relationship("worksheet", "worksheets/sheet1.xml"),
        }
        types = {main: f"{CONTENT}.spreadsheetml.sheet.main+xml", sheet: f"{CONTENT}.spreadsheetml.worksheet+xml"}
    parts["_rels/.rels"] = relationship("officeDocument", main)
    parts["[Content_Types].xml"] = (
        f'<Types xmlns="{PACKAGE}/content-types">'
        f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>' +
        "".join(f'<Override PartName="/{name}" ContentType="{value}"/>' for name, value in types.items()) + '</Types>'
    )
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for name, value in parts.items():
            archive.writestr(name, value)


def write_pdf(path, text):
    escaped = [re.sub(r"([()\\])", r"\\\1", line) for line in text.splitlines()]
    content = ("BT /F1 12 Tf 50 740 Td 16 TL " +
               " T* ".join(f"({line}) Tj" for line in escaped) + " ET").encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref = len(output)
    output.extend((f"xref\n0 {len(offsets)+1}\n0000000000 65535 f \n" +
                   "".join(f"{offset:010d} 00000 n \n" for offset in offsets) +
                   f"trailer\n<< /Size {len(offsets)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").encode("ascii"))
    with path.open("xb") as handle:
        handle.write(output)


def write_sample(path, text):
    if path.suffix in (".docx", ".xlsx"):
        write_office(path, text)
    elif path.suffix == ".pdf":
        write_pdf(path, text)
    else:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
