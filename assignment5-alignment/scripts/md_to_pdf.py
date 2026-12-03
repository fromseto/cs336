"""Convert a GitHub-flavored Markdown report with embedded PNG images and Unicode math
into a clean, typeset PDF using fpdf2 + system DejaVu TrueType fonts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from fpdf import FPDF

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


class ReportPDF(FPDF):
    def __init__(self, doc_title: str) -> None:
        super().__init__(orientation="P", unit="mm", format="Letter")
        self.doc_title = doc_title
        self.set_auto_page_break(auto=True, margin=16)
        self.set_margins(15, 16, 15)
        self.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
        self.add_font("DejaVu", "I", str(FONT_DIR / "DejaVuSans-Oblique.ttf"))
        self.add_font("DejaVu", "BI", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf"))
        self.add_font("DejaVuMono", "", str(FONT_DIR / "DejaVuSansMono.ttf"))
        self.add_font("DejaVuMono", "B", str(FONT_DIR / "DejaVuSansMono-Bold.ttf"))
        self.alias_nb_pages()

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "I", 7.5)
        self.set_text_color(110, 110, 110)
        self.cell(0, 6, self.doc_title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(210, 210, 210)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2.5)
        self.set_text_color(25, 25, 25)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"Page {self.page_no()} / {{nb}}", align="C")


def strip_inline_md(text: str) -> str:
    # Keep bold/italic clean or turn into plain Unicode text safe for multi_cell
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    return text


def render_markdown_to_pdf(md_path: Path, pdf_path: Path, title: str) -> None:
    pdf = ReportPDF(doc_title=title)
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            pdf.ln(2.2)
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            pdf.ln(1.5)
            pdf.set_draw_color(190, 190, 190)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(2.5)
            i += 1
            continue

        # Fenced code / equation block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            block_text = "\n".join(code_lines)
            pdf.set_fill_color(244, 246, 248)
            pdf.set_draw_color(215, 220, 226)
            pdf.set_font("DejaVuMono", "", 7.5)
            pdf.set_text_color(30, 35, 45)
            pdf.multi_cell(usable_w, 4.0, block_text, border=1, fill=True, padding=2.0)
            pdf.ln(2.0)
            continue

        # Image: ![caption](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            caption, img_rel = img_m.group(1), img_m.group(2)
            img_path = (md_path.parent / img_rel).resolve()
            if img_path.exists():
                if pdf.get_y() > pdf.h - 85:
                    pdf.add_page()
                pdf.image(str(img_path), x=pdf.l_margin, w=usable_w)
                if caption:
                    pdf.ln(1.0)
                    pdf.set_font("DejaVu", "I", 7.8)
                    pdf.set_text_color(90, 90, 90)
                    pdf.multi_cell(usable_w, 3.8, caption, align="C")
                    pdf.set_text_color(25, 25, 25)
                pdf.ln(3.0)
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            table_rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [strip_inline_md(c.strip()) for c in lines[i].strip().strip("|").split("|")]
                table_rows.append(cells)
                i += 1
            # drop separator row (index 1)
            header = table_rows[0]
            body = table_rows[2:]
            ncols = len(header)
            # Compute proportional column widths from max text length
            max_lens = [max(len(r[c]) if c < len(r) else 0 for r in [header] + body) + 2 for c in range(ncols)]
            total_len = sum(max_lens) or 1
            col_ws = [usable_w * (ml / total_len) for ml in max_lens]

            pdf.set_font("DejaVu", "", 7.3)
            pdf.set_draw_color(200, 205, 210)
            with pdf.table(
                col_widths=col_ws,
                line_height=4.2,
                text_align="LEFT",
                padding=1.2,
                borders_layout="HORIZONTAL_LINES",
            ) as table:
                hdr_row = table.row()
                pdf.set_font("DejaVu", "B", 7.3)
                pdf.set_fill_color(234, 240, 246)
                for c in range(ncols):
                    hdr_row.cell(header[c] if c < len(header) else "")
                pdf.set_font("DejaVu", "", 7.1)
                pdf.set_fill_color(255, 255, 255)
                for row_data in body:
                    r = table.row()
                    for c in range(ncols):
                        r.cell(row_data[c] if c < len(row_data) else "")
            pdf.ln(2.5)
            continue

        # Headings
        if stripped.startswith("# "):
            pdf.set_font("DejaVu", "B", 15.5)
            pdf.set_text_color(20, 45, 80)
            pdf.multi_cell(usable_w, 7.2, strip_inline_md(stripped[2:]))
            pdf.set_draw_color(42, 157, 143)
            pdf.set_line_width(0.5)
            pdf.line(pdf.l_margin, pdf.get_y() + 0.5, pdf.w - pdf.r_margin, pdf.get_y() + 0.5)
            pdf.set_line_width(0.2)
            pdf.ln(3.5)
            pdf.set_text_color(25, 25, 25)
            i += 1
            continue

        if stripped.startswith("## "):
            if pdf.get_y() > pdf.h - 40:
                pdf.add_page()
            pdf.ln(2.5)
            pdf.set_font("DejaVu", "B", 12.0)
            pdf.set_text_color(29, 53, 87)
            pdf.multi_cell(usable_w, 5.8, strip_inline_md(stripped[3:]))
            pdf.ln(1.2)
            pdf.set_text_color(25, 25, 25)
            i += 1
            continue

        if stripped.startswith("### "):
            if pdf.get_y() > pdf.h - 32:
                pdf.add_page()
            pdf.ln(1.5)
            pdf.set_font("DejaVu", "B", 10.0)
            pdf.set_text_color(38, 70, 83)
            pdf.multi_cell(usable_w, 5.0, strip_inline_md(stripped[4:]))
            pdf.ln(0.8)
            pdf.set_text_color(25, 25, 25)
            i += 1
            continue

        # Blockquote
        if stripped.startswith("> "):
            quote_lines = []
            while i < n and lines[i].strip().startswith("> "):
                quote_lines.append(lines[i].strip()[2:])
                i += 1
            pdf.set_fill_color(245, 249, 248)
            pdf.set_draw_color(42, 157, 143)
            pdf.set_font("DejaVu", "I", 8.6)
            pdf.multi_cell(usable_w, 4.4, strip_inline_md(" ".join(quote_lines)), border="L", fill=True, padding=2.0)
            pdf.ln(1.8)
            continue

        # Bullet / numbered list item
        bullet_m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if bullet_m:
            indent_spaces = len(bullet_m.group(1))
            marker = "•" if bullet_m.group(2) in ("-", "*") else bullet_m.group(2)
            body_text = bullet_m.group(3)
            indent_mm = min(14.0, 4.0 + indent_spaces * 1.5)
            pdf.set_font("DejaVu", "", 8.7)
            pdf.set_text_color(25, 25, 25)
            pdf.set_x(pdf.l_margin + indent_mm)
            pdf.multi_cell(usable_w - indent_mm, 4.4, f"{marker} {strip_inline_md(body_text)}")
            pdf.ln(0.6)
            i += 1
            continue

        # Normal paragraph (coalesce consecutive plain lines)
        para_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", "|", "> ", "![", "---", "***"))
            and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i])
        ):
            para_lines.append(lines[i].strip())
            i += 1
        pdf.set_font("DejaVu", "", 8.9)
        pdf.set_text_color(25, 25, 25)
        pdf.multi_cell(usable_w, 4.5, strip_inline_md(" ".join(para_lines)))
        pdf.ln(1.5)

    pdf.output(str(pdf_path))
    print(f"[pdf] Wrote {pdf_path} ({pdf.page_no()} pages)", flush=True)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: md_to_pdf.py <input.md> <output.pdf> [title]")
    md_path = Path(sys.argv[1])
    pdf_path = Path(sys.argv[2])
    title = sys.argv[3] if len(sys.argv) > 3 else md_path.stem
    render_markdown_to_pdf(md_path, pdf_path, title)


if __name__ == "__main__":
    main()
