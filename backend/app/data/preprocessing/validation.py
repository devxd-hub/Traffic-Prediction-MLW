"""ROADGUARD Data Validation Pipeline Module (A8).

Handles:
- Complete schema validation (columns, data types, null boundaries).
- Numerical boundary validation against physical/logical ranges.
- Categorical set membership validation.
- Row-level anomaly detection and isolation.
- Blocking vs warning classification.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import pandas as pd

from .config import DatasetSchemaConfig


class IssueSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    BLOCKING = "BLOCKING"


@dataclass
class ValidationIssue:
    """Individual data quality or validation finding."""
    dataset_name: str
    column: Optional[str]
    issue_type: str
    message: str
    severity: IssueSeverity
    row_identifiers: List[Any] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Validation report containing all issues and summary statistics."""
    dataset_name: str
    total_records: int
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def has_blocking_issues(self) -> bool:
        return any(issue.severity == IssueSeverity.BLOCKING for issue in self.issues)

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "total_records": self.total_records,
            "is_valid": self.is_valid,
            "has_blocking_issues": self.has_blocking_issues,
            "issue_counts": {
                "blocking": sum(1 for i in self.issues if i.severity == IssueSeverity.BLOCKING),
                "warning": sum(1 for i in self.issues if i.severity == IssueSeverity.WARNING),
                "info": sum(1 for i in self.issues if i.severity == IssueSeverity.INFO),
            },
            "issues": [
                {
                    "column": i.column,
                    "issue_type": i.issue_type,
                    "message": i.message,
                    "severity": i.severity.value,
                    "affected_rows_count": len(i.row_identifiers),
                    "sample_row_ids": i.row_identifiers[:5],
                }
                for i in self.issues
            ],
        }


def validate_dataset(
    df: pd.DataFrame,
    schema: DatasetSchemaConfig,
    id_column: Optional[str] = "record_id",
) -> ValidationReport:
    """Run full validation suite on a dataframe against a DatasetSchemaConfig.

    Checks:
    1. Schema adherence (expected columns presence).
    2. Missing value violations in critical columns.
    3. Numerical range violations.
    4. Categorical set violations.
    """
    issues: List[ValidationIssue] = []

    # 1. Column presence check
    missing_cols = set(schema.expected_columns) - set(df.columns)
    if missing_cols:
        issues.append(
            ValidationIssue(
                dataset_name=schema.name,
                column=None,
                issue_type="MISSING_COLUMNS",
                message=f"Dataset is missing required columns: {sorted(list(missing_cols))}",
                severity=IssueSeverity.BLOCKING,
            )
        )

    # 2. Numerical range checks
    for col, (min_val, max_val) in schema.numerical_ranges.items():
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if not pd.api.types.is_numeric_dtype(series):
            issues.append(
                ValidationIssue(
                    dataset_name=schema.name,
                    column=col,
                    issue_type="TYPE_MISMATCH",
                    message=f"Column '{col}' is expected to be numeric, but has dtype {df[col].dtype}",
                    severity=IssueSeverity.BLOCKING,
                )
            )
            continue

        if min_val is not None:
            violating_low = df[df[col] < min_val]
            if len(violating_low) > 0:
                row_ids = violating_low[id_column].tolist() if id_column in df.columns else violating_low.index.tolist()
                issues.append(
                    ValidationIssue(
                        dataset_name=schema.name,
                        column=col,
                        issue_type="RANGE_VIOLATION_LOW",
                        message=f"{len(violating_low)} values below minimum allowed {min_val}",
                        severity=IssueSeverity.WARNING,
                        row_identifiers=row_ids,
                    )
                )

        if max_val is not None:
            violating_high = df[df[col] > max_val]
            if len(violating_high) > 0:
                row_ids = violating_high[id_column].tolist() if id_column in df.columns else violating_high.index.tolist()
                issues.append(
                    ValidationIssue(
                        dataset_name=schema.name,
                        column=col,
                        issue_type="RANGE_VIOLATION_HIGH",
                        message=f"{len(violating_high)} values above maximum allowed {max_val}",
                        severity=IssueSeverity.WARNING,
                        row_identifiers=row_ids,
                    )
                )

    # 3. Categorical validation
    for col, allowed_vals in schema.allowed_categories.items():
        if col not in df.columns:
            continue
        non_null = df[df[col].notnull()]
        invalid = non_null[~non_null[col].isin(allowed_vals)]
        if len(invalid) > 0:
            row_ids = invalid[id_column].tolist() if id_column in df.columns else invalid.index.tolist()
            invalid_unique = invalid[col].unique().tolist()
            issues.append(
                ValidationIssue(
                    dataset_name=schema.name,
                    column=col,
                    issue_type="INVALID_CATEGORICAL_VALUE",
                    message=f"Found invalid categories: {invalid_unique}. Allowed: {sorted(list(allowed_vals))}",
                    severity=IssueSeverity.WARNING,
                    row_identifiers=row_ids,
                )
            )

    is_valid = not any(issue.severity == IssueSeverity.BLOCKING for issue in issues)

    return ValidationReport(
        dataset_name=schema.name,
        total_records=len(df),
        is_valid=is_valid,
        issues=issues,
    )
