"""Export the editable Phase 2 Markdown report to a styled PDF.

Install: python -m pip install -r requirements-report.txt
Run:     python scripts/export_phase2_report.py
"""

import argparse
from html import escape
from pathlib import Path
import re
import textwrap

try:
    from markdown_it import MarkdownIt
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image, LongTable, PageBreak, Paragraph, Preformatted,
        SimpleDocTemplate, Spacer, TableStyle,
    )
except ImportError as exc:
    raise SystemExit(
        "Missing report dependency. Run: python -m pip install -r requirements-report.txt"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
BLUE = colors.HexColor("#006b98")
INK = colors.HexColor("#243b53")
WIDTH = A4[0] - 36 * mm
STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle("ReportBody", fontName="Helvetica", fontSize=9.5,
                          leading=14, spaceAfter=7, textColor=INK))
STYLES.add(ParagraphStyle("ReportCell", parent=STYLES["ReportBody"],
                          fontSize=7.5, leading=10, spaceAfter=0,
                          splitLongWords=True))
STYLES.add(ParagraphStyle("ReportCode", fontName="Courier", fontSize=7,
                          leading=10, backColor=colors.HexColor("#f1f5f9"),
                          borderPadding=7, spaceBefore=5, spaceAfter=10))
for level, size in [(1, 18), (2, 14), (3, 11.5), (4, 10)]:
    STYLES.add(ParagraphStyle(f"ReportH{level}", parent=STYLES["ReportBody"],
                              fontName="Helvetica-Bold", fontSize=size,
                              leading=size * 1.25, spaceBefore=13,
                              spaceAfter=8, keepWithNext=True, textColor=BLUE))
STYLES.add(ParagraphStyle("CoverText", parent=STYLES["ReportBody"],
                          alignment=TA_CENTER, spaceAfter=11))
for level, size in [(1, 21), (2, 14), (3, 11)]:
    STYLES.add(ParagraphStyle(f"CoverH{level}", parent=STYLES["CoverText"],
                              fontName="Helvetica-Bold", fontSize=size,
                              leading=size * 1.25, spaceBefore=10,
                              spaceAfter=10, textColor=BLUE if level == 1 else INK))


def inline(children):
    """Render Markdown inline text without executing raw HTML."""
    result = []
    links = []
    for token in children or []:
        kind = token.type
        if kind == "text":
            result.append(escape(token.content))
        elif kind in ("softbreak", "hardbreak"):
            result.append("<br/>" if kind == "hardbreak" else " ")
        elif kind == "code_inline":
            result.append(f'<font face="Courier">{escape(token.content)}</font>')
        elif kind in ("strong_open", "strong_close", "em_open", "em_close"):
            result.append({"strong_open": "<b>", "strong_close": "</b>",
                           "em_open": "<i>", "em_close": "</i>"}[kind])
        elif kind == "link_open":
            href = token.attrGet("href") or ""
            remote = href.startswith(("https://", "http://"))
            links.append((remote, href))
            if remote:
                result.append(f'<link href="{escape(href, quote=True)}" color="#006b98">')
        elif kind == "link_close":
            remote, href = links.pop()
            result.append("</link>" if remote else f" ({escape(href)})")
        elif kind == "image":
            result.append(escape(token.content))
    return "".join(result)


def image_flow(token, source_dir, cover=False):
    src = token.attrGet("src") or ""
    if re.match(r"^[a-zA-Z]+://", src):
        raise ValueError(f"Save report images locally before export: {src}")
    path = (source_dir / src).resolve()
    if not path.is_file():
        raise ValueError(f"Report image does not exist: {path}")
    picture = Image(str(path))
    max_width, max_height = (34 * mm, 34 * mm) if cover else (WIDTH, 165 * mm)
    scale = min(max_width / picture.imageWidth, max_height / picture.imageHeight)
    picture.drawWidth = picture.imageWidth * scale
    picture.drawHeight = picture.imageHeight * scale
    picture.hAlign = "CENTER"
    picture.spaceAfter = 10
    picture.keepWithNext = not cover  # a caption follows the image: keep both on one page
    return picture


def render(tokens, source_dir, cover=False):
    story = []
    depth = 0
    bullet_pending = False
    i = 0
    while i < len(tokens):
        token = tokens[i]
        kind = token.type
        if kind == "table_open":
            rows, row = [], []
            i += 1
            while tokens[i].type != "table_close":
                current = tokens[i]
                if current.type == "tr_open":
                    row = []
                elif current.type == "inline":
                    row.append(Paragraph(inline(current.children), STYLES["ReportCell"]))
                elif current.type == "tr_close":
                    rows.append(row)
                i += 1
            if rows:
                table = LongTable(rows, colWidths=[WIDTH / len(rows[0])] * len(rows[0]),
                                  repeatRows=1, hAlign="CENTER")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5f1f6")),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.7, BLUE),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#dce4eb")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]))
                story.extend([table, Spacer(1, 10)])
        elif kind == "heading_open":
            level = min(int(token.tag[1]), 4)
            style = (f"CoverH{min(level, 3)}" if cover else f"ReportH{level}")
            story.append(Paragraph(inline(tokens[i + 1].children), STYLES[style]))
            i += 2
        elif kind == "paragraph_open":
            content = tokens[i + 1]
            children = content.children or []
            images = [child for child in children if child.type == "image"]
            for child in images:
                story.append(image_flow(child, source_dir, cover))
            text_children = [child for child in children if child.type != "image"]
            text = inline(text_children)
            if text.strip():
                style = STYLES["CoverText" if cover else "ReportBody"]
                if depth:
                    style = ParagraphStyle("ListBody", parent=style,
                                           leftIndent=12 * depth, firstLineIndent=-8)
                    if bullet_pending:
                        text = "&#8226; " + text
                        bullet_pending = False
                story.append(Paragraph(text, style))
            i += 2
        elif kind in ("bullet_list_open", "ordered_list_open"):
            depth += 1
        elif kind in ("bullet_list_close", "ordered_list_close"):
            depth -= 1
        elif kind == "list_item_open":
            bullet_pending = True
        elif kind in ("fence", "code_block"):
            wrapped = "\n".join(
                part for line in token.content.rstrip().splitlines()
                for part in (textwrap.wrap(line, 103, replace_whitespace=False,
                                           drop_whitespace=False) or [""])
            )
            story.append(Preformatted(wrapped, STYLES["ReportCode"]))
        elif kind == "hr":
            story.append(Spacer(1, 10))
        # Raw HTML is ignored; the cover break is handled explicitly below.
        i += 1
    return story


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BLUE)
    canvas.line(18 * mm, 16 * mm, A4[0] - 18 * mm, 16 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(INK)
    canvas.drawString(18 * mm, 11 * mm, "CSE382 | City Hotel Booking Demand | Phase 2")
    canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, str(doc.page))
    canvas.restoreState()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "reports/phase2/FINAL_REPORT.md")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output/pdf/Phase_2_Report.pdf")
    args = parser.parse_args()
    source = args.source.resolve()
    text = source.read_text(encoding="utf-8")
    sections = re.split(r'<div\s+style="page-break-after: always; break-after: page;"\s*>\s*</div>',
                        text, maxsplit=1)
    if len(sections) != 2:
        parser.error("Keep the cover page-break marker in FINAL_REPORT.md.")
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    story = render(md.parse(sections[0]), source.parent, cover=True)
    story.append(PageBreak())
    story.extend(render(md.parse(sections[1]), source.parent))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(args.output), pagesize=A4,
                            rightMargin=18 * mm, leftMargin=18 * mm,
                            topMargin=17 * mm, bottomMargin=23 * mm,
                            title="CSE382 Phase 2 Final Project Report",
                            author="Project team")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Exported: {args.output.resolve()}")
    if "TODO" in text:
        print("Draft preview: TODO placeholders remain. Complete them before submission.")


if __name__ == "__main__":
    main()
