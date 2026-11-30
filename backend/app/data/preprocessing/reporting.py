"""ROADGUARD Quality Reporting Module.

Generates structured JSON quality audits and markdown summaries of data validation and preprocessing.
"""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
import pandas as pd

from .validation import ValidationReport


def generate_markdown_report(report: ValidationReport) -> str:
    """Generate a clean GitHub-style Markdown audit summary."""
    lines = [
        f"# ROADGUARD Data Quality Report: {report.dataset_name}",
        "",
        f"- **Total Records**: {report.total_records}",
        f"- **Validation Status**: {'✅ PASSED' if report.is_valid else '❌ BLOCKED'}",
        f"- **Has Blocking Issues**: {'Yes' if report.has_blocking_issues else 'No'}",
        "",
        "## Issue Summary",
        "",
        "| Severity | Issue Type | Column | Affected Rows | Description |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    if not report.issues:
        lines.append("| INFO | None | - | 0 | All schema checks and range constraints passed. |")
    else:
        for issue in report.issues:
            col_name = issue.column or "-"
            lines.append(
                f"| **{issue.severity.value}** | `{issue.issue_type}` | `{col_name}` | {len(issue.row_identifiers)} | {issue.message} |"
            )

    lines.append("")
    return "\n".join(lines)


def save_reports(
    report: ValidationReport,
    output_dir: Union[str, Path],
) -> Tuple[Path, Path]:
    """Save both JSON and Markdown validation reports."""
    from typing import Tuple
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / f"{report.dataset_name}_validation_report.json"
    md_path = out_path / f"{report.dataset_name}_validation_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report.summary_dict(), f, indent=2)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(generate_markdown_report(report))

    return json_path, md_path
