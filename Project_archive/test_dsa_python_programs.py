import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ------------------------------------------------------------
# CONTROLLED DSA PYTHON-CODE TESTER
#
# This is a cautious screening runner, NOT a complete security
# sandbox. It rejects imports and selected dangerous operations,
# runs each remaining program in a separate Python process,
# applies a timeout, and captures output.
#
# Do not use this as a security boundary for hostile code.
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "dsa_accepted_records.jsonl"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "python_execution_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_CSV = OUTPUT_DIR / "python_execution_report.csv"
DETAILS_JSONL = OUTPUT_DIR / "python_execution_details.jsonl"
SUMMARY_TXT = OUTPUT_DIR / "python_execution_summary.txt"

TIMEOUT_SECONDS = 3
MAX_OUTPUT_CHARS = 12000
MAX_CODE_CHARS = 20000

EXPLICIT_CODE_TYPES = {"python_code", "coding"}

# Calls that are unnecessary for ordinary beginner DSA examples
# and can enable dynamic execution, filesystem, or environment access.
BLOCKED_CALLS = {
    "open", "exec", "eval", "compile", "__import__",
    "input", "breakpoint", "help", "globals", "locals",
    "vars", "getattr", "setattr", "delattr"
}
BLOCKED_IMPORT_ROOTS = {
    "os", "sys", "subprocess", "socket", "requests", "urllib",
    "http", "ftplib", "shutil", "pathlib", "tempfile",
    "multiprocessing", "threading", "ctypes", "pickle",
    "importlib", "builtins"
}

def clean(value):
    return str(value or "").strip()

def normalize_output(value):
    # Ignore trailing whitespace and blank lines, but preserve
    # meaningful spaces within lines.
    return "\n".join(line.rstrip() for line in str(value).strip().splitlines()).strip()

def is_placeholder(value):
    text = clean(value).lower()
    return (
        not text
        or text in {"none", "null", "n/a", "na"}
        or text.startswith("not applicable")
        or text.startswith("not provided")
    )

def normalize_code(code):
    code = str(code or "").strip()

    # Repair only the common extraction case where the entire
    # multi-line program is stored with literal backslash-n sequences.
    if "\n" not in code and "\\n" in code:
        code = code.replace("\\r\\n", "\n").replace("\\n", "\n")

    return code

def static_safety_check(tree):
    reasons = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            reasons.append("Imports are not permitted in automatic execution")
            continue

        if isinstance(node, ast.Name):
            if node.id in BLOCKED_CALLS:
                reasons.append(f"Blocked name used: {node.id}")
            if node.id.startswith("__"):
                reasons.append(f"Dunder name used: {node.id}")

        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            reasons.append(f"Dunder attribute used: {node.attr}")

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                reasons.append(f"Blocked call: {node.func.id}")

    return sorted(set(reasons))

def run_one(code):
    if not code:
        return "NEEDS_REVIEW", "", "No Python code supplied"

    if len(code) > MAX_CODE_CHARS:
        return "NEEDS_REVIEW", "", "Code exceeds configured size limit"

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return "SYNTAX_ERROR", "", f"Line {exc.lineno}: {exc.msg}"

    safety_reasons = static_safety_check(tree)
    if safety_reasons:
        return "NEEDS_REVIEW", "", "; ".join(safety_reasons)

    # Run in a fresh temporary working directory and a separate
    # interpreter process. Timeout prevents a program running forever.
    with tempfile.TemporaryDirectory(prefix="dsa_code_test_") as temp_dir:
        temp_path = Path(temp_dir)
        program_path = temp_path / "student_program.py"
        program_path.write_text(code, encoding="utf-8")

        env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1"
        }

        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-S", str(program_path)],
                cwd=temp_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT_SECONDS,
                check=False
            )
        except subprocess.TimeoutExpired:
            return "TIMEOUT", "", f"Program exceeded {TIMEOUT_SECONDS} seconds"
        except Exception as exc:
            return "RUNNER_ERROR", "", str(exc)

        stdout = completed.stdout[:MAX_OUTPUT_CHARS]
        stderr = completed.stderr[:MAX_OUTPUT_CHARS]

        if completed.returncode != 0:
            detail = stderr.strip() or f"Process exit code: {completed.returncode}"
            return "RUNTIME_ERROR", stdout, detail

        return "EXECUTED", stdout, stderr.strip()

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}\n"
        "Confirm dsa_accepted_records.jsonl is inside dataset\\processed."
    )

records = []
with INPUT_FILE.open("r", encoding="utf-8") as file:
    for line_no, line in enumerate(file, start=1):
        if line.strip():
            record = json.loads(line)
            record["_line_number"] = line_no
            records.append(record)

results = []
details = []
for record in records:
    content_type = clean(record.get("content_type")).lower()
    raw_code = clean(record.get("python_code"))

    # Only run records explicitly labelled as code. Records with code
    # text under concept/problem/algorithm labels are not auto-executed.
    if content_type not in EXPLICIT_CODE_TYPES:
        continue

    code = normalize_code(raw_code)
    expected = clean(record.get("expected_output"))

    status, actual_output, detail = run_one(code)

    if status == "EXECUTED":
        if is_placeholder(expected):
            final_status = "EXECUTED_NO_EXPECTED_OUTPUT"
        elif normalize_output(actual_output) == normalize_output(expected):
            final_status = "PASS_OUTPUT_MATCH"
        else:
            final_status = "OUTPUT_MISMATCH"
            detail = (
                (detail + "\n") if detail else ""
            ) + "Actual output does not match submitted expected output."

    else:
        final_status = status

    result = {
        "input_line": record["_line_number"],
        "record_id": clean(record.get("record_id")),
        "category": clean(record.get("category")),
        "topic": clean(record.get("topic")),
        "content_type": content_type,
        "title": clean(record.get("title")),
        "status": final_status,
        "actual_output": actual_output,
        "expected_output": expected,
        "detail": detail,
        "source_file": clean(record.get("source_file")),
        "source_sheet": clean(record.get("source_sheet")),
        "source_row": clean(record.get("source_row"))
    }
    results.append(result)

    detail_record = dict(record)
    detail_record.pop("_line_number", None)
    detail_record["execution_status"] = final_status
    detail_record["actual_output"] = actual_output
    detail_record["execution_detail"] = detail
    details.append(detail_record)

fieldnames = list(results[0].keys()) if results else [
    "input_line", "record_id", "category", "topic", "content_type",
    "title", "status", "actual_output", "expected_output", "detail",
    "source_file", "source_sheet", "source_row"
]

with REPORT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

with DETAILS_JSONL.open("w", encoding="utf-8") as file:
    for item in details:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

from collections import Counter
counts = Counter(item["status"] for item in results)

summary_lines = [
    "DSA PYTHON EXECUTION REVIEW SUMMARY",
    "=" * 48,
    f"Records selected (content_type python_code/coding): {len(results)}",
]
for status, count in sorted(counts.items()):
    summary_lines.append(f"{status}: {count}")

summary_lines += [
    "",
    "IMPORTANT SAFETY AND INTERPRETATION NOTES:",
    "- This runner is a cautious screening tool, not a complete security sandbox.",
    "- Imports and selected risky operations are blocked from automatic execution.",
    "- Each accepted program runs in a separate interpreter with a 3-second timeout.",
    "- Programs requiring input(), imports, or other blocked features are sent for review.",
    "- PASS_OUTPUT_MATCH means only that captured stdout matches the submitted output.",
    "- It does NOT prove algorithm correctness for all possible inputs.",
    "- Review OUTPUT_MISMATCH, RUNTIME_ERROR, TIMEOUT and NEEDS_REVIEW manually.",
    "",
    "OUTPUT FILES:",
    str(REPORT_CSV),
    str(DETAILS_JSONL),
]
SUMMARY_TXT.write_text("\n".join(summary_lines), encoding="utf-8")

print("\nDSA PYTHON EXECUTION REVIEW COMPLETED")
print("=" * 46)
print(f"Selected records: {len(results)}")
for status, count in sorted(counts.items()):
    print(f"{status}: {count}")
print("\nGenerated:")
print(REPORT_CSV)
print(DETAILS_JSONL)
print(SUMMARY_TXT)
