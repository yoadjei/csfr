"""The Word manuscript: every table of the paper must reach the docx. pandoc
drops a whole table, silently, when a column spec carries @{} inside a
\\multicolumn; the note rows of the generated tables all do."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

TABLE = r"""\begin{table}
\caption{TABLE 2. A table with a note row.}
\begin{tabular}{@{}l*{2}{r}@{}}
\toprule
Method & L1 & L3 \\
\midrule
CSFR & 27.62 & 26.24 \\
\bottomrule
\multicolumn{3}{@{}p{\linewidth}@{}}{\footnotesize A long note under the table.} \\
\multicolumn{3}{@{}l}{\footnotesize A short note.} \\
\end{tabular}
\end{table}
"""


def _mod():
    spec = importlib.util.spec_from_file_location("build_ieee_docx", ROOT / "scripts" / "build_ieee_docx.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_column_padding_is_removed_from_every_spec():
    out = _mod().drop_column_padding(TABLE)
    assert "@{}" not in out
    assert r"\begin{tabular}{l*{2}{r}}" in out
    assert r"\multicolumn{3}{p{\linewidth}}" in out and r"\multicolumn{3}{l}" in out
    assert "27.62 & 26.24" in out


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_a_table_with_a_note_row_reaches_pandoc():
    def native(tex: str) -> str:
        return subprocess.run(["pandoc", "-f", "latex", "-t", "native"], input=tex.encode(),
                              capture_output=True, check=True).stdout.decode()
    assert "Table" not in native(TABLE)  # the failure this guards against
    out = native(_mod().drop_column_padding(TABLE))
    # native output holds one Str per word
    assert "Table" in out and 'Str "27.62"' in out and 'Str "short"' in out and 'Str "long"' in out


def test_the_docx_side_keeps_a_sign_in_its_own_run(tmp_path):
    """pandoc writes a minus sign and its number as two runs with no space; the
    runs of a cell must be joined as written, or -7.60 reads as 7.60."""
    import docx
    d = docx.Document()
    cell = d.add_table(rows=1, cols=2).rows[0].cells
    p = cell[0].paragraphs[0]
    p.add_run("−")
    p.add_run("7.60")
    cell[1].paragraphs[0].add_run("[−")
    cell[1].paragraphs[0].add_run("8.54, ")
    cell[1].paragraphs[0].add_run("+0.73]")
    d.save(tmp_path / "t.docx")
    assert _mod().docx_table_numbers(tmp_path / "t.docx") == [[["-7.60", "-8.54", "+0.73"]]]


def test_the_docx_side_keeps_an_exponent_apart_from_its_base(tmp_path):
    """1.2 x 10^4 is the base 10 and the superscript 4: read as 10 4, not 104."""
    import docx
    from docx.oxml import parse_xml
    m = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    d = docx.Document()
    p = d.add_table(rows=1, cols=1).rows[0].cells[0].paragraphs[0]
    p._p.append(parse_xml(
        f'<m:oMath xmlns:m="{m}"><m:r><m:t>1.2×</m:t></m:r><m:sSup><m:e><m:r><m:t>10</m:t></m:r></m:e>'
        f'<m:sup><m:r><m:t>4</m:t></m:r></m:sup></m:sSup></m:oMath>'))
    p.add_run(" and ")
    p._p.append(parse_xml(  # a signed exponent is two runs inside one superscript
        f'<m:oMath xmlns:m="{m}"><m:sSup><m:e><m:r><m:t>10</m:t></m:r></m:e>'
        f'<m:sup><m:r><m:t>−</m:t></m:r><m:r><m:t>6</m:t></m:r></m:sup></m:sSup></m:oMath>'))
    d.save(tmp_path / "t.docx")
    assert _mod().docx_table_numbers(tmp_path / "t.docx") == [[["1.2", "10", "4", "10", "-6"]]]


def test_the_table_check_reads_tabularx_and_note_rows():
    """The check compares the numbers of every row with the docx, so it must see
    the same tables and rows pandoc writes: tabularx too, and one-cell note rows."""
    tex = TABLE + r"""\begin{table}
\begin{tabularx}{\linewidth}{l X}
\toprule
CF1 & exactly 5 pixels \\
\bottomrule
\end{tabularx}
\end{table}
"""
    tables = _mod().tex_table_numbers(_mod().drop_column_padding(tex))
    assert len(tables) == 2
    assert tables[0] == [["1", "3"], ["27.62", "26.24"], [], []]
    assert tables[1] == [["1", "5"]]


def test_figures_reach_word_as_png(tmp_path):
    """Word cannot display a PDF image: it prints an empty frame. Each figure
    is rasterised to a PNG fine enough to print sharp at full text width."""
    import pymupdf
    m = _mod()
    figs = tmp_path / "figures"
    figs.mkdir()
    doc = pymupdf.open()
    page = doc.new_page(width=504, height=200)                      # 7 x 2.8 in, as a full-width figure
    page.draw_rect(pymupdf.Rect(20, 20, 200, 120), color=(0, 0, 0), fill=(0.2, 0.4, 0.8))
    doc.save(figs / "f.pdf")
    tex = "\\includegraphics[width=\\textwidth]{figures/f.pdf}\nText.\n"
    out = m.png_figures(tex, tmp_path, tmp_path / "build")
    png = tmp_path / "build" / "figures" / "f.png"
    assert png.exists() and ".pdf" not in out and png.as_posix() in out
    from PIL import Image
    with Image.open(png) as im:
        assert im.width == 7 * m.FIGURE_DPI and im.mode == "RGB"


def test_a_table_stays_on_one_page_with_its_caption(tmp_path):
    """A table that breaks after its header row leaves the header and caption
    at the foot of one page and the numbers on the next: no row may split,
    and the caption and every row but the last are kept with the next."""
    import docx
    m = _mod()
    d = docx.Document()
    cap = d.add_paragraph("TABLE 8. A caption.")
    t = d.add_table(rows=3, cols=2)
    d.add_paragraph("Text after.")
    m.keep_tables_together(d)
    assert cap.paragraph_format.keep_with_next and cap.paragraph_format.keep_together  # a long caption too
    qn = m.qn_w
    for i, row in enumerate(t.rows):
        assert row._tr.trPr is not None and row._tr.trPr.find(qn("cantSplit")) is not None
        keep = [p.paragraph_format.keep_with_next for c in row.cells for p in c.paragraphs]
        assert all(keep) if i < len(t.rows) - 1 else not any(keep)
