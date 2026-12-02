"""Build a Publication-Grade Formatted DOCX Report from the Markdown Final Report.

Reads ``report/Credit_Risk_Scoring_Final_Report.md`` and generates
``report/Credit_Risk_Scoring_Final_Report.docx`` with:
    - Dedicated Cover Page (Course, Project Title, Group 3 Members, ITER SOA, Dec 2026)
    - Structured Executive Navigation / Outline
    - Running Header & Dynamic Page X of Y Footer (suppressed on Cover Page)
    - Styled Academic Tables (navy headers, alternating shading, repeating headers)
    - Embedded 300 DPI PNG Figures with Centered Captions
    - Shaded Monospace Code & Log Blocks (Appendices A & B)
    - Clean Math Symbol Rendering for DOCX Prose
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x1B, 0x7F, 0x79)
DARK_TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED_GRAY = RGBColor(0x5A, 0x65, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, border_color: str = "D0D7DE") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E5E9F0"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _prevent_row_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _repeat_header_row(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_page_number_fields(run) -> None:
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def _add_numpages_fields(run) -> None:
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> NUMPAGES </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def _clean_math_text(text: str) -> str:
    """Convert common inline/display LaTeX expressions into clean Unicode DOCX math."""
    # Strip markdown links [label](url) -> label (url) or label
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", text)

    replacements = [
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\mathbf\{([^}]*)\}", r"\1"),
        (r"\\mathcal\{([^}]*)\}", r"\1"),
        (r"\\mathbb\{([^}]*)\}", r"\1"),
        (r"\\hat\{p\}", "p̂"),
        (r"\\hat\{y\}", "ŷ"),
        (r"\\tilde\{\\mathcal\{L\}\}", "L̃"),
        (r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1) / (\2)"),
        (r"\\sum_\{([^}]*)\}\^\{([^}]*)\}", r"Σ[\1..\2] "),
        (r"\\sum_\{([^}]*)\}", r"Σ[\1] "),
        (r"\\arg\\min_\{([^}]*)\}", r"argmin_\1 "),
        (r"\\arg\\max_\{([^}]*)\}", r"argmax_\1 "),
        (r"\\max", "max"),
        (r"\\log", "log"),
        (r"\\sigma", "σ"),
        (r"\\alpha", "α"),
        (r"\\beta", "β"),
        (r"\\gamma", "γ"),
        (r"\\lambda", "λ"),
        (r"\\eta", "η"),
        (r"\\mu", "μ"),
        (r"\\rho", "ρ"),
        (r"\\tau\^\*", "τ*"),
        (r"\\tau", "τ"),
        (r"\\theta", "θ"),
        (r"\\phi", "φ"),
        (r"\\Phi", "Φ"),
        (r"\\Delta", "Δ"),
        (r"\\pm", "±"),
        (r"\\times", "×"),
        (r"\\cdot", "·"),
        (r"\\approx", "≈"),
        (r"\\implies", "⇒"),
        (r"\\rightarrow", "→"),
        (r"\\ge", "≥"),
        (r"\\le", "≤"),
        (r"\\in", "∈"),
        (r"\\land", "∧"),
        (r"\\mid", "|"),
        (r"\\top", "ᵀ"),
        (r"\\left", ""),
        (r"\\right", ""),
        (r"\\big\[", "["),
        (r"\\big\]", "]"),
        (r"\\;", " "),
        (r"\\,", " "),
        (r"\\begin\{pmatrix\}", "["),
        (r"\\end\{pmatrix\}", "]"),
        (r"\\begin\{cases\}", "{ "),
        (r"\\end\{cases\}", " }"),
        (r"\\\\", "; "),
        (r"&", "  "),
    ]
    for pat, rep in replacements:
        text = re.sub(pat, rep, text)

    # Remove $ wrappers around math spans
    text = text.replace("$$", "")
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _add_formatted_runs(paragraph, text: str, base_size: float = 10.5, base_color: RGBColor = DARK_TEXT) -> None:
    """Parse **bold**, *italic*, and `code` spans into formatted docx runs."""
    text = _clean_math_text(text)
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            r = paragraph.add_run(text[pos : match.start()])
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            r = paragraph.add_run(token[2:-2])
            r.bold = True
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
        elif token.startswith("*") and token.endswith("*"):
            r = paragraph.add_run(token[1:-1])
            r.italic = True
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
        elif token.startswith("`") and token.endswith("`"):
            r = paragraph.add_run(token[1:-1])
            r.font.name = "Courier New"
            r.font.size = Pt(max(8.5, base_size - 1.0))
            r.font.color.rgb = NAVY
        pos = match.end()

    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        r.font.size = Pt(base_size)
        r.font.color.rgb = base_color


def _add_code_block(doc: Document, code_lines: List[str], font_size: float = 7.5) -> None:
    """Render a shaded monospace code or architecture diagram block."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    _set_cell_shading(cell, "F6F8FA")
    _set_cell_margins(cell, top=100, bottom=100, left=140, right=120)

    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="1B365D"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="E1E4E8"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="E1E4E8"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="E1E4E8"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(borders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.08
    run = p.add_run("\n".join(code_lines))
    run.font.name = "Courier New"
    run.font.size = Pt(font_size)
    run.font.color.rgb = RGBColor(0x1F, 0x23, 0x28)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_markdown_table(doc: Document, table_lines: List[str]) -> None:
    """Convert pipe-delimited Markdown table lines into a styled DOCX table."""
    parsed_rows: List[List[str]] = []
    alignments: List[str] = []

    for idx, raw in enumerate(table_lines):
        cells = [c.strip() for c in raw.strip().strip("|").split("|")]
        if idx == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    alignments.append("center")
                elif c.endswith(":"):
                    alignments.append("right")
                else:
                    alignments.append("left")
            continue
        parsed_rows.append(cells)

    if not parsed_rows:
        return

    n_cols = len(parsed_rows[0])
    tbl = doc.add_table(rows=len(parsed_rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Compact font size for wider empirical tables
    cell_font_size = 8.0 if n_cols >= 8 else (8.5 if n_cols >= 6 else 9.0)

    for r_idx, row_vals in enumerate(parsed_rows):
        row = tbl.rows[r_idx]
        _prevent_row_split(row)
        if r_idx == 0:
            _repeat_header_row(row)

        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=65, bottom=65, left=75, right=75)

            if r_idx == 0:
                _set_cell_shading(cell, "1B365D")
            elif r_idx % 2 == 0:
                _set_cell_shading(cell, "F4F7FA")

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05

            align = alignments[c_idx] if c_idx < len(alignments) else "left"
            if align == "center":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif align == "right":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            if r_idx == 0:
                run = p.add_run(_clean_math_text(val.replace("**", "")))
                run.bold = True
                run.font.size = Pt(cell_font_size)
                run.font.color.rgb = WHITE
            else:
                _add_formatted_runs(p, val, base_size=cell_font_size, base_color=DARK_TEXT)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _build_cover_page(doc: Document) -> None:
    """Create a formal academic Cover Page matching ITER SOA CSE 2793 metadata."""
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(18)
    p_inst.paragraph_format.space_after = Pt(4)
    r1 = p_inst.add_run("SIKSHA ‘O’ ANUSANDHAN (DEEMED TO BE UNIVERSITY), BHUBANESWAR\n")
    r1.bold = True
    r1.font.size = Pt(13)
    r1.font.color.rgb = NAVY
    r2 = p_inst.add_run(
        "Institute of Technical Education and Research (ITER)\n"
        "Centre for AI & ML | Department of Computer Science & Engineering"
    )
    r2.font.size = Pt(11)
    r2.font.color.rgb = MUTED_GRAY

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.space_before = Pt(28)
    p_course.paragraph_format.space_after = Pt(14)
    rc = p_course.add_run("CSE 2793 – MACHINE LEARNING WORKSHOP 1\nPROJECT 2 TECHNICAL REPORT")
    rc.bold = True
    rc.font.size = Pt(12)
    rc.font.color.rgb = TEAL

    # Title Card
    title_tbl = doc.add_table(rows=1, cols=1)
    title_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tcell = title_tbl.cell(0, 0)
    tcell.width = Inches(6.4)
    _set_cell_shading(tcell, "F2F6FA")
    _set_cell_margins(tcell, top=220, bottom=220, left=220, right=220)
    tcPr = tcell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="16" w:space="0" w:color="1B365D"/>'
            f'<w:bottom w:val="single" w:sz="16" w:space="0" w:color="1B7F79"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    tp = tcell.paragraphs[0]
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(8)
    rt = tp.add_run(
        "END-TO-END CREDIT RISK SCORING SYSTEM\n"
        "Using Leak-Free Machine Learning, Cost-Sensitive Threshold Optimization, "
        "and Explainable AI (SHAP)"
    )
    rt.bold = True
    rt.font.size = Pt(17)
    rt.font.color.rgb = NAVY

    tp_sub = tcell.add_paragraph()
    tp_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp_sub.paragraph_format.space_after = Pt(0)
    rsub = tp_sub.add_run(
        "Empirical Benchmark on Official Statlog (German Credit Data), UCI ID: 144 (DOI: 10.24432/C5NC77)"
    )
    rsub.italic = True
    rsub.font.size = Pt(10)
    rsub.font.color.rgb = MUTED_GRAY

    p_grp = doc.add_paragraph()
    p_grp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_grp.paragraph_format.space_before = Pt(28)
    p_grp.paragraph_format.space_after = Pt(10)
    rg = p_grp.add_run("Submitted by: Section 25E103  |  Group 3")
    rg.bold = True
    rg.font.size = Pt(12)
    rg.font.color.rgb = NAVY

    members = [
        ("Sl. No.", "Student Name", "Registration No.", "Primary Project Responsibility"),
        ("1", "S M Swayansu Santosh", "25E119C96", "Model Training, Stratified 5-Fold CV, SHAP & Fairness Audit"),
        ("2", "Omm Subham Mohanty", "25E113D80", "Pipeline Architecture, Cost Thresholding & Integration"),
        ("3", "Priyansh Patra", "25E116C02", "UCI Data Ingestion, Schema Mapping & Statistical EDA"),
        ("4", "Mohammad Farhan Ali", "25E101A51", "Feature Engineering, Winsorization, VIF, RFECV & Docs"),
    ]
    mtbl = doc.add_table(rows=len(members), cols=4)
    mtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(mtbl)
    for r_i, row_data in enumerate(members):
        row = mtbl.rows[r_i]
        _prevent_row_split(row)
        for c_i, val in enumerate(row_data):
            cell = row.cells[c_i]
            _set_cell_margins(cell, top=80, bottom=80, left=90, right=90)
            if r_i == 0:
                _set_cell_shading(cell, "1B365D")
            elif r_i % 2 == 0:
                _set_cell_shading(cell, "F4F7FA")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_i in (0, 2) else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if r_i == 0:
                r.bold = True
                r.font.color.rgb = WHITE
            else:
                if c_i == 1:
                    r.bold = True
                r.font.color.rgb = DARK_TEXT

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_before = Pt(36)
    rd = p_date.add_run("December 2026\nBhubaneswar, Odisha, India")
    rd.bold = True
    rd.font.size = Pt(11)
    rd.font.color.rgb = NAVY

    doc.add_page_break()


def _configure_document_styles(doc: Document) -> None:
    """Set margins, base Normal style, and running header/footer."""
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK_TEXT
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    # Running Header (pages 2+)
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("CSE 2793 – Machine Learning Workshop 1 | Credit Risk Scoring (Section 25E103, Group 3)")
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = MUTED_GRAY
    hr.italic = True

    # Running Footer (pages 2+)
    ftr = section.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_left = fp.add_run("ITER, Siksha ‘O’ Anusandhan University  |  Page ")
    r_left.font.size = Pt(8.5)
    r_left.font.color.rgb = MUTED_GRAY
    r_pg = fp.add_run()
    r_pg.font.size = Pt(8.5)
    r_pg.font.color.rgb = MUTED_GRAY
    _add_page_number_fields(r_pg)
    r_mid = fp.add_run(" of ")
    r_mid.font.size = Pt(8.5)
    r_mid.font.color.rgb = MUTED_GRAY
    r_tot = fp.add_run()
    r_tot.font.size = Pt(8.5)
    r_tot.font.color.rgb = MUTED_GRAY
    _add_numpages_fields(r_tot)


def build_docx_from_markdown(md_path: Path, docx_path: Path, project_root: Path) -> None:
    """Parse Markdown report and render formatted DOCX deliverable."""
    lines = md_path.read_text(encoding="utf-8").splitlines()

    # Skip cover block in MD up to '## Executive Summary' because we render a richer DOCX cover page
    start_idx = 0
    for idx, line in enumerate(lines):
        if line.strip().startswith("## Executive Summary"):
            start_idx = idx
            break
    body_lines = lines[start_idx:]

    doc = Document()
    _configure_document_styles(doc)
    _build_cover_page(doc)

    i = 0
    n = len(body_lines)
    chapter_started = False

    while i < n:
        line = body_lines[i]
        stripped = line.strip()

        # Skip horizontal rules
        if stripped == "---":
            i += 1
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            code_buf: List[str] = []
            i += 1
            while i < n and not body_lines[i].strip().startswith("```"):
                code_buf.append(body_lines[i])
                i += 1
            i += 1  # consume closing ```
            fsize = 7.2 if lang in ("python", "text") and len(code_buf) > 25 else 8.0
            _add_code_block(doc, code_buf, font_size=fsize)
            continue

        # Image embed: ![Caption](../outputs/figures/...)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            caption = img_match.group(1).strip()
            rel_path = img_match.group(2).strip()
            img_path = (md_path.parent / rel_path).resolve()
            if not img_path.exists():
                img_path = (project_root / rel_path.lstrip("./")).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Inches(6.25))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(8)
                rc = p_cap.add_run(caption)
                rc.italic = True
                rc.font.size = Pt(9.0)
                rc.font.color.rgb = MUTED_GRAY
            i += 1
            continue

        # Markdown pipe table
        if stripped.startswith("|") and i + 1 < n and body_lines[i + 1].strip().startswith("|"):
            tbl_buf: List[str] = []
            while i < n and body_lines[i].strip().startswith("|"):
                tbl_buf.append(body_lines[i])
                i += 1
            _add_markdown_table(doc, tbl_buf)
            continue

        # Headings
        if stripped.startswith("## "):
            heading_text = stripped[3:].strip()
            if chapter_started and (
                heading_text.startswith("Chapter ")
                or heading_text.startswith("Appendix ")
            ):
                doc.add_page_break()
            chapter_started = True
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            # Bottom border accent under major chapters
            pPr = p._p.get_or_add_pPr()
            pPr.append(
                parse_xml(
                    f'<w:pBdr {nsdecls("w")}>'
                    f'<w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/>'
                    f"</w:pBdr>"
                )
            )
            r = p.add_run(_clean_math_text(heading_text))
            r.bold = True
            r.font.size = Pt(15)
            r.font.color.rgb = NAVY
            i += 1
            continue

        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(_clean_math_text(stripped[4:].strip()))
            r.bold = True
            r.font.size = Pt(12)
            r.font.color.rgb = TEAL
            i += 1
            continue

        if stripped.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(_clean_math_text(stripped[5:].strip()))
            r.bold = True
            r.font.size = Pt(10.8)
            r.font.color.rgb = NAVY
            i += 1
            continue

        # Display math block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(_clean_math_text(stripped))
            r.italic = True
            r.font.size = Pt(10.5)
            r.font.color.rgb = NAVY
            i += 1
            continue

        # Bullet list item
        if re.match(r"^[-*]\s+", stripped):
            item_text = re.sub(r"^[-*]\s+", "", stripped)
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.12
            _add_formatted_runs(p, item_text, base_size=10.0)
            i += 1
            continue

        # Numbered list item (top-level or indented sub-item)
        num_match = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if num_match:
            indent_spaces = len(num_match.group(1))
            num_label = num_match.group(2)
            item_text = num_match.group(3).strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28 + (0.22 if indent_spaces >= 2 else 0.0))
            p.paragraph_format.first_line_indent = Inches(-0.22)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.12
            r_num = p.add_run(f"{num_label}. ")
            r_num.bold = True
            r_num.font.size = Pt(10.0)
            r_num.font.color.rgb = NAVY
            _add_formatted_runs(p, item_text, base_size=10.0)
            i += 1
            continue

        # Reference entries [1] ...
        if re.match(r"^\[\d+\]\s+", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.space_after = Pt(4)
            _add_formatted_runs(p, stripped, base_size=9.5)
            i += 1
            continue

        # Regular paragraph (merge consecutive plain lines)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = body_lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith("|")
                or nxt.startswith("$$")
                or nxt.startswith("![")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\s*\d+\.\s+", body_lines[i])
                or re.match(r"^\[\d+\]\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1

        full_para = " ".join(para_lines)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(5)
        _add_formatted_runs(p, full_para, base_size=10.5)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    print(f"[DOCX Builder] Successfully generated: {docx_path}")


def main() -> None:
    """Entry point to generate report/Credit_Risk_Scoring_Final_Report.docx."""
    project_root = Path(__file__).resolve().parent
    md_path = project_root / "report" / "Credit_Risk_Scoring_Final_Report.md"
    docx_path = project_root / "report" / "Credit_Risk_Scoring_Final_Report.docx"
    build_docx_from_markdown(md_path=md_path, docx_path=docx_path, project_root=project_root)


if __name__ == "__main__":
    main()
