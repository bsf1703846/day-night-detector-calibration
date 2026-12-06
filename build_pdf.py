"""Build the Q1 paper PDF from the Markdown draft + figures (reportlab).
Parses the small Markdown subset used in the draft: #, ##, ###, paragraphs,
**bold**, *italic*, bullet lists, | tables |, ![fig](path) + caption lines.
"""
import os, re
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import HexColor
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, PageBreak, HRFlowable)
from reportlab.lib import colors

BASE = os.path.expanduser("~/workspace/Q1_Paper")
MD = os.path.join(BASE, "Q1_Paper_Draft_2026-12-06.md")
OUT = os.path.join(BASE, "Q1_Paper_Draft_2026-12-06.pdf")

NAVY = HexColor("#1a3a5c")
GREY = HexColor("#555555")

def md_inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    s = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", s)
    return s

styles = {
    "title": ParagraphStyle("title", fontSize=17, leading=21, textColor=NAVY,
                            alignment=TA_CENTER, spaceAfter=6, fontName="Helvetica-Bold"),
    "author": ParagraphStyle("author", fontSize=11, leading=14, alignment=TA_CENTER,
                             spaceAfter=2),
    "h1": ParagraphStyle("h1", fontSize=14, leading=17, textColor=NAVY, spaceBefore=14,
                         spaceAfter=6, fontName="Helvetica-Bold"),
    "h2": ParagraphStyle("h2", fontSize=12, leading=15, textColor=NAVY, spaceBefore=10,
                         spaceAfter=4, fontName="Helvetica-Bold"),
    "h3": ParagraphStyle("h3", fontSize=11, leading=14, spaceBefore=8, spaceAfter=3,
                         fontName="Helvetica-Bold"),
    "body": ParagraphStyle("body", fontSize=10.5, leading=14.5, alignment=TA_JUSTIFY,
                           spaceAfter=6),
    "bullet": ParagraphStyle("bullet", parent=ParagraphStyle("b", fontSize=10.5, leading=14.5,
                             alignment=TA_JUSTIFY, leftIndent=14, bulletIndent=6, spaceAfter=3)),
    "caption": ParagraphStyle("caption", fontSize=9, leading=12, textColor=GREY,
                              alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontSize=8.5, leading=11),
    "cellh": ParagraphStyle("cellh", fontSize=8.5, leading=11, fontName="Helvetica-Bold",
                            textColor=colors.white),
    "cellc": ParagraphStyle("cellc", fontSize=8.5, leading=11, alignment=TA_CENTER),
    "cellhc": ParagraphStyle("cellhc", fontSize=8.5, leading=11, fontName="Helvetica-Bold",
                             textColor=colors.white, alignment=TA_CENTER),
}

def parse_table(lines, i):
    rows = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        rows.append(cells)
        i += 1
    # drop the separator row (---)
    rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
    return rows, i

def build():
    with open(MD) as f:
        lines = f.read().splitlines()
    story = []
    i = 0
    first_title = True
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            if m:
                path = os.path.join(BASE, m.group(2))
                if "author_photo" in path:
                    # Author bio: photo on the LEFT, biography text on the right.
                    bio_paras = []
                    j = i + 1
                    while j < len(lines):
                        t = lines[j].strip()
                        if t.startswith("## ") or t.startswith("# "):
                            break
                        if t:
                            bio_paras.append(Paragraph(md_inline(t), styles["body"]))
                        j += 1
                    img = Image(path)
                    img._restrictSize(32 * mm, 46 * mm)
                    img.hAlign = "CENTER"
                    t = Table([[img, bio_paras]], colWidths=[38 * mm, 132 * mm])
                    t.setStyle(TableStyle([
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ("TOPPADDING", (0, 0), (-1, -1), 2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ]))
                    story.append(t)
                    story.append(Spacer(1, 6))
                    i = j
                    continue
                img = Image(path)
                img._restrictSize(170 * mm, 110 * mm)
                img.hAlign = "CENTER"
                story.append(img)
            i += 1
            continue
        if s.startswith("**Figure") or s.startswith("**Table"):
            story.append(Paragraph(md_inline(s), styles["caption"]))
            i += 1
            continue
        if s.startswith("|"):
            rows, i = parse_table(lines, i)
            if not rows:
                continue
            data = []
            for r_i, r in enumerate(rows):
                st = styles["cellhc"] if r_i == 0 else styles["cellh"]
                row = []
                for c_i, c in enumerate(r):
                    # numeric cells centred, first column left
                    if r_i == 0:
                        row.append(Paragraph(md_inline(c), styles["cellhc"]))
                    elif c_i == 0:
                        row.append(Paragraph(md_inline(c), styles["cell"]))
                    else:
                        row.append(Paragraph(md_inline(c), styles["cellc"]))
                data.append(row)
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#eef2f7")]),
                ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#9fb3c8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(t)
            story.append(Spacer(1, 6))
            continue
        if s.startswith("### "):
            story.append(Paragraph(md_inline(s[4:]), styles["h3"]))
        elif s.startswith("## "):
            story.append(Paragraph(md_inline(s[3:]), styles["h2"]))
        elif s.startswith("# "):
            if first_title:
                story.append(Paragraph(md_inline(s[2:]), styles["title"]))
                first_title = False
            else:
                story.append(Paragraph(md_inline(s[2:]), styles["h1"]))
        elif s.startswith("---"):
            story.append(HRFlowable(width="100%", thickness=0.6, color=NAVY, spaceAfter=6))
        elif s.startswith("- "):
            story.append(Paragraph(md_inline(s[2:]), styles["bullet"], bulletText="•"))
        elif s.startswith("**") and s.endswith("**") and len(s) < 120:
            story.append(Paragraph(md_inline(s), styles["author"]))
        else:
            # author / affiliation lines right after the title
            if story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("title", "author"):
                story.append(Paragraph(md_inline(s), styles["author"]))
            else:
                story.append(Paragraph(md_inline(s), styles["body"]))
        i += 1

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawCentredString(A4[0] / 2, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(OUT, pagesize=A4, topMargin=18 * mm, bottomMargin=16 * mm,
                            leftMargin=20 * mm, rightMargin=20 * mm,
                            title="Confidence Reliability of YOLOv10 under Day-to-Night Shift",
                            author="Hafiz Muhammad Ishaq")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("PDF built:", OUT, os.path.getsize(OUT), "bytes")

if __name__ == "__main__":
    build()
