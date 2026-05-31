"""
Read an Excel file, normalize the company names in the 'Name' column, and write
the cleaned data to a NEW Excel file. All original columns are preserved; two
audit columns ('Original Name' and 'Status') are appended for review.

Usage:
    python normalize_excel.py                          # defaults, no AI
    python normalize_excel.py --ai                     # defaults, with AI
    python normalize_excel.py input.xlsx output.xlsx   # explicit paths, no AI
    python normalize_excel.py input.xlsx output.xlsx --ai

Defaults: input  = dummy_input.xlsx (next to this script)
          output = <input>_cleaned.xlsx  (or _cleaned_ai.xlsx with --ai)

AI mode reads ANTHROPIC_API_KEY from the environment or a .env file sitting
next to normalize-names.py.
"""

import os
import sys
import importlib.util

from openpyxl import load_workbook
from openpyxl.styles import Font

HERE = os.path.dirname(os.path.abspath(__file__))

# normalize-names.py has a hyphen in its filename, so import it via importlib.
spec = importlib.util.spec_from_file_location(
    "normalize_names", os.path.join(HERE, "normalize-names.py")
)
mod = importlib.util.module_from_spec(spec)
sys.modules["normalize_names"] = mod  # needed for @dataclass to resolve __module__
spec.loader.exec_module(mod)
NameNormalizer = mod.NameNormalizer

NAME_COL = "Name"
ARIAL = Font(name="Arial")
ARIAL_BOLD = Font(name="Arial", bold=True)


def main() -> None:
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_ai = "--ai" in sys.argv

    in_path = positional[0] if positional else os.path.join(HERE, "dummy_input.xlsx")
    if len(positional) >= 2:
        out_path = positional[1]
    else:
        base, ext = os.path.splitext(in_path)
        out_path = f"{base}_cleaned{'_ai' if use_ai else ''}{ext}"

    wb = load_workbook(in_path)
    ws = wb.active

    header = [c.value for c in ws[1]]
    if NAME_COL not in header:
        sys.exit(f"No '{NAME_COL}' column in {in_path}; headers were: {header}")
    name_idx = header.index(NAME_COL) + 1  # openpyxl columns are 1-based

    # Pass 1: collect every name so the AI classification is one batched call.
    names = []
    for row in range(2, ws.max_row + 1):
        v = ws.cell(row=row, column=name_idx).value
        names.append("" if v is None else str(v))

    nn = NameNormalizer(use_ai=use_ai)
    nn.prepare(names)

    # Append audit columns.
    last = ws.max_column
    orig_col, status_col = last + 1, last + 2
    ws.cell(row=1, column=orig_col, value="Original Name").font = ARIAL_BOLD
    ws.cell(row=1, column=status_col, value="Status").font = ARIAL_BOLD

    # Pass 2: normalize and write back.
    counts = {}
    for i, row in enumerate(range(2, ws.max_row + 1)):
        original = names[i]
        cleaned, status = nn.normalize(original)
        counts[status] = counts.get(status, 0) + 1
        ws.cell(row=row, column=name_idx, value=cleaned).font = ARIAL
        ws.cell(row=row, column=orig_col, value=original).font = ARIAL
        ws.cell(row=row, column=status_col, value=status).font = ARIAL

    ws.column_dimensions[ws.cell(row=1, column=orig_col).column_letter].width = 26
    ws.column_dimensions[ws.cell(row=1, column=status_col).column_letter].width = 18

    wb.save(out_path)

    mode = "WITH AI" if use_ai else "WITHOUT AI"
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"[{mode}] {len(names)} names ({summary})")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
