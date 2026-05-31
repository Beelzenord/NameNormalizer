"""
Test script for NameNormalizer, driven by the Name column of dummy_input.xlsx.

Run without AI:  python test_normalize.py
Run with AI:     python test_normalize.py --ai
                 (reads ANTHROPIC_API_KEY from the environment or a .env file
                  sitting next to normalize-names.py)
"""

import sys
import os
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# normalize-names.py uses a hyphen in its filename, so import via importlib.
spec = importlib.util.spec_from_file_location(
    "normalize_names", os.path.join(HERE, "normalize-names.py")
)
mod = importlib.util.module_from_spec(spec)
sys.modules["normalize_names"] = mod  # needed for @dataclass to resolve __module__
spec.loader.exec_module(mod)
NameNormalizer = mod.NameNormalizer

EXCEL_PATH = os.path.join(HERE, "dummy_input.xlsx")

# Fallback list, used only if the Excel file is missing.
FALLBACK_NAMES = [
    "NORDLYS SHIPPING AS", "DNB BANK ASA", "NTNU HOLDING AS",
    "VY BUSS AS", "Aker Solutions AS",
]


def read_names_from_excel(path: str, column: str = "Name") -> list:
    """Return the non-empty values of `column` from the first sheet."""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(rows)]
    idx = header.index(column)
    names = []
    for row in rows:
        val = row[idx] if idx < len(row) else None
        if val is not None and str(val).strip():
            names.append(str(val))
    wb.close()
    return names


def run(names: list, use_ai: bool) -> None:
    label = "WITH AI" if use_ai else "WITHOUT AI"
    print(f"\n{'=' * 64}")
    print(f"  {label}  ({len(names)} names)")
    print(f"{'=' * 64}")

    nn = NameNormalizer(use_ai=use_ai)
    nn.prepare(names)  # one batched AI call here (if use_ai + key available)

    for name in names:
        result, status = nn.normalize(name)
        marker = "" if status in ("unchanged", "skipped_mixed_case") else "  <-- changed"
        arrow = f"  ->  {result}" if result != name else ""
        print(f"  [{status:<18}] {name}{arrow}{marker}")

    # Surface AI-specific log entries (errors / skips) explicitly.
    notable = [e for e in nn.review_log
               if e.get("decision") in ("ai_error", "ai_skipped")]
    if notable:
        print("\n  AI notes:")
        for e in notable:
            print(f"    - {e['decision']}: {e.get('note', '')}")


if __name__ == "__main__":
    use_ai = "--ai" in sys.argv

    if os.path.isfile(EXCEL_PATH):
        names = read_names_from_excel(EXCEL_PATH)
        print(f"Loaded {len(names)} names from {os.path.basename(EXCEL_PATH)}")
    else:
        names = FALLBACK_NAMES
        print(f"{os.path.basename(EXCEL_PATH)} not found; using fallback list")

    run(names, use_ai=False)
    if use_ai:
        run(names, use_ai=True)
    else:
        print("\n  (Re-run with --ai to test AI classification.)")
