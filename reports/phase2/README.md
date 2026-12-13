# Phase 2 report

**Edit the [combined final report](FINAL_REPORT.md).** It starts with a cover page containing spaces for all six names, student IDs, and GitHub usernames. The six task sections follow it in the same document.

Each person fills in their own task section in that combined report. Change headings/tables and add figures as needed. Use actual verified results, replace TODOs, and coordinate changes to shared sections in WhatsApp. Everyone chooses their own branch name.

## Export directly to PDF

First set up the Python 3.12 environment from the [main README](../../README.md#setup). Then, with it activated, install the optional report packages once from the repository root:

```bash
python -m pip install -r requirements-report.txt -c constraints-py312.txt
```

This adds three packages that only the PDF export uses. The models and tests do not need them, and the versions of the other packages do not change.

| Package | Tested version | Why it is needed |
| --- | --- | --- |
| `reportlab` | 4.5.1 | Writes the PDF |
| `markdown-it-py` | 4.3.0 | Reads the Markdown report |
| `mdurl` | 0.1.2 | Installed automatically, because `markdown-it-py` needs it |

After editing the report, generate the PDF:

```bash
python scripts/export_phase2_report.py
```

Open `output/pdf/Phase_2_Report.pdf`. Run the same export command whenever the Markdown or images change. The exporter applies the college cover/logo, team table, A4 pages, blue headings, wrapped tables, inline images, and page numbers. No manual copying into Word is needed.

Complete shared sections and remove TODOs/example instructions before submission. The current output is a template preview, not a completed report. Keep the cover page-break marker. Insert actual image Markdown outside fenced examples; missing image files stop export with an error. Linked supporting files stay separate from the PDF.

Put each caption in the paragraph directly below its image. Since 13 December 2026 the exporter keeps an image and the paragraph after it on the same page.

Supported content: headings, paragraphs, lists, tables, local PNG/JPG images, captions, code blocks, and links. Raw HTML styling is ignored except for the cover separator; use Markdown for report content.

Pictures and supporting files go in [assets/](assets/README.md). Every task section in the combined report has image/caption and attachment examples.

See the [Phase 2 task guide](../../PHASE_2_README.md) for responsibilities and deadlines.
