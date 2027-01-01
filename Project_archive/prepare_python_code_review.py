import ast
import csv
import json
from pathlib import Path

# ------------------------------------------------------------
# PREPARE PYTHON PROGRAMS FOR REVIEW
# This script parses code but NEVER executes student code.
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "dsa_accepted_records.jsonl"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "python_code_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES_FILE = OUTPUT_DIR / "python_code_candidates.jsonl"
REPORT_FILE = OUTPUT_DIR / "python_code_static_report.csv"
SUMMARY_FILE = OUTPUT_DIR / "python_code_static_summary.txt"

CODE_TYPES = {"python_code", "coding"}

# Calls/imports that should be reviewed before any manual execution.
RISKY_NAMES = {
    "open", "exec", "eval", "compile", "__import__",
    "input", "breakpoint"
}
RISKY_MODULES = {
    "os", "subprocess", "socket", "requests", "urllib",
    "http", "ftplib", "shutil", "pathlib", "multiprocessing",
    "threading", "ctypes", "pickle", "builtins"
}

def clean(value):
    return str(value or "").strip()

def is_placeholder(value):
    text = clean(value).lower()
    return (
        not text
        or text in {"none", "null", "n/a", "na"}
        or text.startswith("not applicable")
        or text.startswith("not provided")
    )

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

records = []
with INPUT_FILE.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        record["_line_number"] = line_number
        records.append(record)

candidates = []
report_rows = []

for record in records:
    content_type = clean(record.get("content_type")).lower()
    code = clean(record.get("python_code"))

    # Include records explicitly labelled as code, plus records
    # containing code even if their content_type is inconsistent.
    if content_type not in CODE_TYPES and not code:
        continue

    flags = []
    syntax_status = "NOT CHECKED"
    risky_items = []

    if is_placeholder(code):
        flags.append("Python code is missing or placeholder")
    else:
        try:
            tree = ast.parse(code)
            syntax_status = "PASS"

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Name) and func.id in RISKY_NAMES:
                        risky_items.append(f"call:{func.id}")
                    elif isinstance(func, ast.Attribute):
                        if func.attr in RISKY_NAMES:
                            risky_items.append(f"attribute_call:{func.attr}")

                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in RISKY_MODULES:
                            risky_items.append(f"import:{root}")

                elif isinstance(node, ast.ImportFrom):
                    root = (node.module or "").split(".")[0]
                    if root in RISKY_MODULES:
                        risky_items.append(f"import:{root}")

            if risky_items:
                flags.append(
                    "Review before execution: " + ", ".join(sorted(set(risky_items)))
                )

        except SyntaxError as error:
            syntax_status = "FAIL"
            flags.append(
                f"Python syntax error at line {error.lineno}: {error.msg}"
            )

    expected_output = clean(record.get("expected_output"))
    if is_placeholder(expected_output):
        flags.append("Expected output missing or placeholder")

    item = dict(record)
    item.pop("_line_number", None)
    item["static_syntax_status"] = syntax_status
    item["static_review_flags"] = flags
    candidates.append(item)

    report_rows.append({
        "input_line": record["_line_number"],
        "record_id": clean(record.get("record_id")),
        "category": clean(record.get("category")),
        "topic": clean(record.get("topic")),
        "content_type": clean(record.get("content_type")),
        "title": clean(record.get("title")),
        "syntax_status": syntax_status,
        "expected_output_present": not is_placeholder(expected_output),
        "review_flags": " | ".join(flags),
        "source_file": clean(record.get("source_file")),
        "source_sheet": clean(record.get("source_sheet")),
        "source_row": clean(record.get("source_row")),
    })

with CANDIDATES_FILE.open("w", encoding="utf-8") as file:
    for item in candidates:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

fieldnames = list(report_rows[0].keys()) if report_rows else []
with REPORT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    if fieldnames:
        writer.writeheader()
        writer.writerows(report_rows)

syntax_pass = sum(row["syntax_status"] == "PASS" for row in report_rows)
syntax_fail = sum(row["syntax_status"] == "FAIL" for row in report_rows)
syntax_not_checked = sum(row["syntax_status"] == "NOT CHECKED" for row in report_rows)
needs_review = sum(bool(row["review_flags"]) for row in report_rows)
expected_present = sum(row["expected_output_present"] for row in report_rows)

summary = [
    "PYTHON CODE STATIC VALIDATION SUMMARY",
    "=" * 48,
    f"Code candidates found: {len(candidates)}",
    f"Syntax parse passed: {syntax_pass}",
    f"Syntax parse failed: {syntax_fail}",
    f"Syntax not checked (missing code): {syntax_not_checked}",
    f"Records with expected output present: {expected_present}",
    f"Records flagged for review: {needs_review}",
    "",
    "IMPORTANT:",
    "This script only parses Python syntax and flags selected risky operations.",
    "It does NOT execute submitted code and does NOT prove algorithm correctness.",
    "A syntax PASS does not guarantee that a program runs or produces the right answer.",
    "Do not execute student code that imports or uses file, network, process, or",
    "dynamic-execution features without a separate security review.",
    "",
    "OUTPUT FILES:",
    str(CANDIDATES_FILE),
    str(REPORT_FILE),
]
SUMMARY_FILE.write_text("\n".join(summary), encoding="utf-8")

print("\nPYTHON CODE STATIC CHECK COMPLETED")
print("=" * 42)
print(f"Code candidates: {len(candidates)}")
print(f"Syntax PASS: {syntax_pass}")
print(f"Syntax FAIL: {syntax_fail}")
print(f"Syntax not checked: {syntax_not_checked}")
print(f"Records flagged: {needs_review}")
print("\nGenerated:")
print(CANDIDATES_FILE)
print(REPORT_FILE)
print(SUMMARY_FILE)
