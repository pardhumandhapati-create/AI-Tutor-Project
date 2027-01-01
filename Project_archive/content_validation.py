import json
import re
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

# ------------------------------------------------------------
# DSA DATASET - AUTOMATED CONTENT COMPLETENESS CHECK
# This script does NOT prove that explanations or algorithms
# are technically correct. It only identifies records needing
# closer human review.
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "dsa_accepted_records.jsonl"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "content_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REVIEW_JSONL = OUTPUT_DIR / "records_for_manual_review.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "content_validation_summary.txt"
CSV_FILE = OUTPUT_DIR / "content_validation_report.csv"
XLSX_FILE = OUTPUT_DIR / "content_validation_report.xlsx"

CONTENT_TYPE_MAP = {
    "concept": "concept",
    "concept / definition": "concept",
    "worked_example": "worked_example",
    "worked example": "worked_example",
    "example": "worked_example",
    "algorithm": "algorithm",
    "algorithm / step-by-step method": "algorithm",
    "python_code": "python_code",
    "python program": "python_code",
    "coding": "python_code",
    "problem": "problem",
    "problem solving / complexity": "problem",
    "complexity": "problem",
}

PLACEHOLDER_STARTS = (
    "not applicable",
    "n/a",
    "na",
    "none",
    "not provided",
    "to be added",
    "enter here",
)

def clean(value):
    return str(value or "").strip()

def norm(value):
    return re.sub(r"\s+", " ", clean(value).lower())

def is_placeholder(value):
    value = norm(value)
    return any(value == p or value.startswith(p + " ") for p in PLACEHOLDER_STARTS)

def fingerprint(record):
    text = norm(record.get("title")) + "|" + norm(record.get("content"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find input file:\n{INPUT_FILE}\n"
        "Check that dsa_accepted_records.jsonl is inside "
        "dataset\\processed."
    )

records = []
with INPUT_FILE.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {line_no}: {exc}")
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_no} is not a JSON object.")
        item["_line_number"] = line_no
        records.append(item)

if not records:
    raise ValueError("The input JSONL file contains no records.")

# Find exact title+content duplicates within this accepted file.
duplicate_groups = defaultdict(list)
for i, record in enumerate(records):
    duplicate_groups[fingerprint(record)].append(i)

duplicate_indexes = set()
for indexes in duplicate_groups.values():
    if len(indexes) > 1:
        duplicate_indexes.update(indexes)

report_rows = []
manual_review_records = []
category_counts = Counter()
type_counts = Counter()
flag_counts = Counter()

for index, record in enumerate(records):
    flags = []
    category = clean(record.get("category"))
    content_type = clean(record.get("content_type"))
    title = clean(record.get("title"))
    content = clean(record.get("content"))
    code = clean(record.get("python_code"))
    expected = clean(record.get("expected_output"))
    time_complexity = clean(record.get("time_complexity"))
    space_complexity = clean(record.get("space_complexity"))

    category_counts[category or "MISSING"] += 1
    type_counts[content_type or "MISSING"] += 1

    # Basic completeness checks
    for field in ("category", "topic", "difficulty", "content_type", "title", "content"):
        if not clean(record.get(field)):
            flags.append(f"Missing required field: {field}")

    if len(content) < 30:
        flags.append("Very short content: manually check whether explanation is sufficient")

    if title and norm(title) == norm(content):
        flags.append("Title and content are identical")

    # Suggest standardized content type without changing source data.
    canonical_type = CONTENT_TYPE_MAP.get(norm(content_type))
    if not canonical_type:
        flags.append(f"Unrecognized content_type label: {content_type}")
    elif canonical_type != content_type:
        flags.append(f"Standardization suggested: content_type -> {canonical_type}")

    # Code and output completeness checks. Placeholder text is not treated as code.
    if canonical_type == "python_code":
        if not code or is_placeholder(code):
            flags.append("Python-code record has no usable python_code")
        if not expected or is_placeholder(expected):
            flags.append("Python-code record has no usable expected_output")

    # Complexity fields are worth checking for algorithm/problem records.
    if canonical_type in ("algorithm", "problem"):
        if not time_complexity or is_placeholder(time_complexity):
            flags.append("Time complexity missing or placeholder")
        if not space_complexity or is_placeholder(space_complexity):
            flags.append("Space complexity missing or placeholder")

    if index in duplicate_indexes:
        flags.append("Possible exact duplicate based on normalized title + content")

    # Retain original values; add audit-only fields to report.
    source = clean(record.get("source_file"))
    row = {
        "line_number": record["_line_number"],
        "record_id": clean(record.get("record_id")),
        "category": category,
        "topic": clean(record.get("topic")),
        "content_type_original": content_type,
        "content_type_suggested": canonical_type or "",
        "difficulty": clean(record.get("difficulty")),
        "title": title,
        "has_python_code": bool(code and not is_placeholder(code)),
        "has_expected_output": bool(expected and not is_placeholder(expected)),
        "time_complexity": time_complexity,
        "space_complexity": space_complexity,
        "source_file": source,
        "flags": " | ".join(flags),
        "flag_count": len(flags),
    }
    report_rows.append(row)

    for flag in flags:
        flag_counts[flag.split(":")[0]] += 1

    if flags:
        review_item = dict(record)
        review_item.pop("_line_number", None)
        review_item["automated_review_flags"] = flags
        manual_review_records.append(review_item)

# Write records needing manual review as JSONL.
with REVIEW_JSONL.open("w", encoding="utf-8") as f:
    for item in manual_review_records:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

# Write CSV report (available even if Excel library is not installed).
import csv
fieldnames = list(report_rows[0].keys())
with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(report_rows)

# Write Excel report if openpyxl is installed.
excel_created = False
try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Record Checks"
    ws.append(fieldnames)
    for row in report_rows:
        ws.append([row.get(field, "") for field in fieldnames])

    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for column_cells in ws.columns:
        max_length = max(len(str(cell.value or "")) for cell in column_cells)
        ws.column_dimensions[get_column_letter(column_cells[0].column)].width = min(max(max_length + 2, 12), 45)

    summary = wb.create_sheet("Summary")
    summary.append(["Metric", "Count"])
    summary.append(["Total records checked", len(records)])
    summary.append(["Records flagged for manual review", len(manual_review_records)])
    summary.append(["Records with no automated flags", len(records) - len(manual_review_records)])
    summary.append([])
    summary.append(["Category", "Count"])
    for key, value in sorted(category_counts.items()):
        summary.append([key, value])
    summary.append([])
    summary.append(["Original content type", "Count"])
    for key, value in sorted(type_counts.items()):
        summary.append([key, value])
    for cell in summary[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
    for row_num in (6, 6 + len(category_counts) + 2):
        if row_num <= summary.max_row:
            for cell in summary[row_num]:
                cell.font = Font(bold=True)
    summary.column_dimensions["A"].width = 38
    summary.column_dimensions["B"].width = 18
    wb.save(XLSX_FILE)
    excel_created = True
except ImportError:
    pass

# Summary text
lines = [
    "DSA DATASET - AUTOMATED CONTENT COMPLETENESS CHECK",
    "=" * 58,
    f"Input file: {INPUT_FILE}",
    f"Total records checked: {len(records)}",
    f"Records flagged for manual review: {len(manual_review_records)}",
    f"Records with no automated flags: {len(records) - len(manual_review_records)}",
    "",
    "CATEGORY COUNTS",
    "-" * 30,
]
for key, value in sorted(category_counts.items()):
    lines.append(f"{key}: {value}")

lines += ["", "CONTENT-TYPE COUNTS", "-" * 30]
for key, value in sorted(type_counts.items()):
    lines.append(f"{key}: {value}")

lines += [
    "",
    "IMPORTANT LIMITATION",
    "-" * 30,
    "These checks identify missing fields, placeholders, inconsistent labels,",
    "short content, and possible exact duplicates. They do NOT verify DSA",
    "conceptual correctness, algorithm logic, Python execution, expected output,",
    "or the accuracy of complexity claims. Those require separate review.",
    "",
    "OUTPUT FILES",
    "-" * 30,
    str(REVIEW_JSONL),
    str(CSV_FILE),
]
if excel_created:
    lines.append(str(XLSX_FILE))
else:
    lines.append("Excel report not created because openpyxl is not installed.")
    lines.append("Install it with: python -m pip install openpyxl")

SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")

print("\nAUTOMATED CONTENT CHECK COMPLETED")
print("=" * 42)
print(f"Records checked: {len(records)}")
print(f"Flagged for manual review: {len(manual_review_records)}")
print(f"No automated flags: {len(records) - len(manual_review_records)}")
print("\nGenerated files:")
print(REVIEW_JSONL)
print(CSV_FILE)
print(SUMMARY_FILE)
if excel_created:
    print(XLSX_FILE)
else:
    print("Excel report skipped (openpyxl not installed).")
