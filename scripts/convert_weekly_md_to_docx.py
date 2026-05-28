import argparse
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path_text: str, base_dir: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _set_run_font(run, name="宋体", size=None):
    run.font.name = name
    if size is not None:
        run.font.size = Pt(size)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def _set_doc_defaults(doc: Document):
    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(11)

    for style_name in ["Heading 1", "Heading 2", "Heading 3", "Heading 4"]:
        style = doc.styles[style_name]
        style.font.name = "黑体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.bold = True

    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)


def _clean_inline(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text.strip()


def _add_paragraph(doc: Document, text: str, style=None):
    p = doc.add_paragraph(style=style)
    run = p.add_run(_clean_inline(text))
    _set_run_font(run)
    return p


def _add_code_block(doc: Document, lines):
    for line in lines:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        run = p.add_run(line)
        _set_run_font(run, name="Consolas", size=9.5)


def _parse_table(lines):
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) >= 2 and all(set(cell.replace(":", "").replace("-", "")) == set() for cell in rows[1]):
        rows.pop(1)
    return rows


def _add_table(doc: Document, table_lines):
    rows = _parse_table(table_lines)
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=max(len(row) for row in rows))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, cell_text in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(_clean_inline(cell_text))
            _set_run_font(run)
            if r == 0:
                run.bold = True
                tc_pr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "D9EAF7")
                tc_pr.append(shd)


def _add_image(doc: Document, alt: str, image_path: Path):
    if not image_path.exists():
        _add_paragraph(doc, f"[图片缺失] {image_path}")
        return
    if alt:
        p = doc.add_paragraph()
        run = p.add_run(alt)
        run.bold = True
        _set_run_font(run)
    doc.add_picture(str(image_path), width=Inches(6.7))


def convert(md_path: Path, output_path: Path):
    doc = Document()
    _set_doc_defaults(doc)
    base_dir = md_path.parent
    lines = md_path.read_text(encoding="utf-8").splitlines()

    i = 0
    in_code = False
    code_lines = []
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                _add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        image_match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image_match:
            alt, path_text = image_match.groups()
            _add_image(doc, alt, _resolve(path_text, base_dir))
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            _add_table(doc, table_lines)
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            style = f"Heading {min(level, 4)}"
            p = doc.add_paragraph(style=style)
            run = p.add_run(_clean_inline(text))
            _set_run_font(run, name="黑体")
            i += 1
            continue

        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            run = p.add_run(_clean_inline(stripped[2:]))
            _set_run_font(run)
            i += 1
            continue

        numbered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if numbered:
            p = doc.add_paragraph(style="List Number")
            run = p.add_run(_clean_inline(numbered.group(2)))
            _set_run_font(run)
            i += 1
            continue

        _add_paragraph(doc, stripped)
        i += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    print(output_path)


def main():
    p = argparse.ArgumentParser(description="Convert the weekly markdown draft to a Word document.")
    p.add_argument("--input", default="docs/weekly/weekly_report_2026_05_17_2026_05_23_draft.md")
    p.add_argument("--output", default="docs/weekly/周报_张秋爽_0523.docx")
    args = p.parse_args()
    convert(_resolve(args.input, ROOT), _resolve(args.output, ROOT))


if __name__ == "__main__":
    main()
