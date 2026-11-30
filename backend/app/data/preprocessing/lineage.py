"""Lineage and Audit Trail Tracking for ROADGUARD Preprocessing.

Ensures every processed record can be traced back to its raw origin and records all transformations deterministically.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class TransformationStep:
    """Record of an individual transformation operation."""
    module: str
    operation: str
    parameters: Dict[str, Any]
    records_affected: int
    notes: Optional[str] = None


@dataclass
class LineageTracker:
    """Tracks audit trail and lineage operations for a dataset."""
    dataset_name: str
    source_file: str
    initial_row_count: int
    steps: List[TransformationStep] = field(default_factory=list)

    def record_step(
        self,
        module: str,
        operation: str,
        parameters: Dict[str, Any],
        records_affected: int,
        notes: Optional[str] = None,
    ) -> None:
        """Append a transformation step to the lineage history."""
        self.steps.append(
            TransformationStep(
                module=module,
                operation=operation,
                parameters=parameters,
                records_affected=records_affected,
                notes=notes,
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize audit trail to dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "source_file": self.source_file,
            "initial_row_count": self.initial_row_count,
            "steps": [
                {
                    "module": s.module,
                    "operation": s.operation,
                    "parameters": s.parameters,
                    "records_affected": s.records_affected,
                    "notes": s.notes,
                }
                for s in self.steps
            ],
        }


def assign_lineage_ids(
    df: pd.DataFrame,
    source_dataset_id: str,
    id_column: str = "record_id",
) -> pd.DataFrame:
    """Generate deterministic, unique lineage IDs for each record.

    Format: <source_id>_<row_index>_<content_hash_prefix>
    Ensures complete traceability without mutating raw files.
    """
    df_out = df.copy()
    if id_column in df_out.columns:
        return df_out

    lineage_ids = []
    for idx, row in df_out.iterrows():
        # Hash row values deterministically
        row_str = "|".join(f"{k}:{v}" for k, v in row.items())
        h = hashlib.sha256(row_str.encode("utf-8")).hexdigest()[:8]
        lineage_ids.append(f"{source_dataset_id}_{idx}_{h}")

    df_out.insert(0, id_column, lineage_ids)
    return df_out
