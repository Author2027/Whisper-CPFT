"""Public dataset names used in paper-facing outputs.

Internal identifiers are intentionally preserved for paths, caches, and old
checkpoints. Call :func:`paper_dataset_name` only when writing public metadata,
tables, or reports.
"""

from typing import Any


PAPER_DATASET_NAMES = {
    "ADReSS-IS2020": "ADReSS",
    "ADReSSo21": "ADReSSo",
    "Pitt": "DB",
}


def paper_dataset_name(internal_name: Any) -> str:
    """Return the paper-facing name for an internal dataset identifier."""

    key = str(internal_name)
    return PAPER_DATASET_NAMES.get(key, key)
